"""每卡持有不同的专家。注意力、路由器、词嵌入和输出头在各卡复制。"""

import math

import torch
import torch.distributed as dist
from torch import nn

from basic_training.model import Transformer

from .dispatch import CommunicationTimer, dispatch, restore
from .grouped import expert_mlp


class MoE(nn.Module):
    def __init__(self, width, hidden, experts, top_k, rank, world, backend, timer):
        super().__init__()
        self.router = nn.Linear(width, experts, bias=False)
        self.world, self.top_k, self.backend, self.timer = world, top_k, backend, timer
        # 路由偏置只影响选择，输出仍按原始概率加权。
        self.register_buffer("bias", torch.zeros(experts))
        self.register_buffer(
            "counts", torch.zeros(experts, dtype=torch.long), persistent=False
        )

        def weights(out_features, in_features):
            # 所有 rank 按同一随机数顺序逐个初始化专家，只保留本卡的权重。
            local = experts // world
            bound = 1 / math.sqrt(in_features)
            w = torch.empty(local, out_features, in_features)
            for i in range(experts):
                target = w[i % local] if i // local == rank else torch.empty_like(w[0])
                target.uniform_(-bound, bound)
            return nn.Parameter(w)

        self.up = weights(hidden, width)
        self.down = weights(width, hidden)

    def forward(self, x):
        flat = x.flatten(0, 1)
        with torch.autocast(x.device.type, enabled=False):
            probs = self.router(flat.float()).softmax(-1)
            selected = (probs + self.bias).topk(self.top_k, dim=-1).indices
            weights = probs.gather(1, selected)
            # Top-1 保留选中专家的概率，否则归一化到 1 后路由器没有梯度。
            if self.top_k > 1:
                weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        ids = selected.flatten()
        counts = torch.zeros_like(self.counts).scatter_add_(
            0, ids, torch.ones_like(ids)
        )
        if self.training and torch.is_grad_enabled():
            self.counts.add_(counts)
        order = ids.argsort(stable=True)
        if torch.is_autocast_enabled(x.device.type):
            flat = flat.to(torch.get_autocast_dtype(x.device.type))
        routed = flat[order // self.top_k]

        def compute(tokens, sizes):
            return expert_mlp(tokens, self.up, self.down, sizes, self.backend)

        result = dispatch(routed, counts, self.world, self.timer, compute)
        output = restore(result, order).view(flat.size(0), self.top_k, -1)
        return (output.float() * weights.unsqueeze(-1)).sum(1).view_as(x)


class ExpertTransformer(Transformer):
    def __init__(
        self,
        *,
        experts=4,
        top_k=2,
        backend="auto",
        balance_rate=0.0,
        parallel=True,
        seed=42,
        **config,
    ):
        self.world = dist.get_world_size() if parallel and dist.is_initialized() else 1
        self.rank = dist.get_rank() if self.world > 1 else 0
        if experts < 1 or experts % self.world or not 1 <= top_k <= experts:
            raise ValueError("专家数必须能被卡数整除，top_k 必须在 1 到专家数之间")
        if backend not in ("auto", "loop", "grouped") or balance_rate < 0:
            raise ValueError("无效的专家计算方式或负载均衡步长")
        if config.get("recompute") == "full":
            raise ValueError("完整块重计算会重复统计路由，请使用 none 或 selective")
        self.experts, self.top_k, self.backend = experts, top_k, backend
        self.balance_rate = balance_rate
        self.timer = CommunicationTimer()
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            super().__init__(**config)
        self.register_buffer(
            "loads",
            torch.zeros(len(self.blocks), experts, dtype=torch.long),
            persistent=False,
        )

    def _make_block(self, width, heads, hidden):
        block = super()._make_block(width, heads, hidden)
        block.ffn = MoE(
            width,
            hidden,
            self.experts,
            self.top_k,
            self.rank,
            self.world,
            self.backend,
            self.timer,
        )
        return block

    def _expert_weights(self):
        return {p for block in self.blocks for p in (block.ffn.up, block.ffn.down)}

    def parameter_counts(self):
        local = sum(p.numel() for p in self._expert_weights())
        shared = sum(p.numel() for p in self.parameters()) - local
        total_experts = local * self.world
        return (
            shared + total_experts,
            shared + total_experts // self.experts * self.top_k,
        )

    @torch.no_grad()
    def finish_grad_sync(self):
        # 专家已经收到所有来源卡的梯度。共享参数还需逐卡相加。
        if self.world > 1:
            private = self._expert_weights()
            for p in self.parameters():
                if p not in private:
                    dist.all_reduce(p.grad)
                p.grad.div_(self.world)
        counts = torch.stack([block.ffn.counts for block in self.blocks])
        if self.world > 1:
            dist.all_reduce(counts)
        self.loads.add_(counts)
        for block, load in zip(self.blocks, counts):
            block.ffn.counts.zero_()
            if self.balance_rate:
                correction = (load.float().mean() - load).sign()
                block.ffn.bias.add_(correction, alpha=self.balance_rate)
