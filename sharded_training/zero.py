"""稠密 Transformer 的 ZeRO 分片。每个进程使用相同数量的有效 token。"""

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _pad(flat):
    # 每个进程的通信缓冲区必须等长，尾部补零只参与通信。
    extra = -flat.numel() % dist.get_world_size()
    return F.pad(flat, (0, extra)) if extra else flat


def _local(flat):
    return flat.chunk(dist.get_world_size())[dist.get_rank()]


def _reduce_scatter(grad):
    flat = _pad(grad.reshape(-1).contiguous())
    local = flat.new_empty(flat.numel() // dist.get_world_size())
    dist.reduce_scatter_tensor(local, flat)
    return local.div_(dist.get_world_size())


def _gather(local):
    full = local.new_empty(local.numel() * dist.get_world_size())
    dist.all_gather_into_tensor(full, local.contiguous())
    return full


class ShardedAdamW(torch.optim.AdamW):
    """ZeRO-1/2 只将本进程负责的参数区间交给 AdamW。"""

    def __init__(self, model, *, stage, **kwargs):
        if stage not in (1, 2):
            raise ValueError("ShardedAdamW 支持第一、第二阶段")
        self.stage = stage
        self.shards = {}
        for param in model.parameters():
            if not param.requires_grad:
                continue
            if not param.is_contiguous():
                raise ValueError("需要连续存储的模型参数")
            # 整除时直接共享原参数存储。补齐时只保留本地分片的副本。
            flat = param.detach().view(-1)
            padded = _pad(flat)
            shard = _local(padded)
            if padded is not flat:
                shard = shard.clone()
            self.shards[param] = nn.Parameter(shard)
        super().__init__(self.shards.values(), **kwargs)
        if stage == 2:
            for param in self.shards:
                param.register_post_accumulate_grad_hook(self._partition_gradient)

    def _partition_gradient(self, param):
        # 每次反向立即归约并释放完整梯度。各小批次只累加本地分片。
        local = _reduce_scatter(param.grad)
        param.grad = None
        shard = self.shards[param]
        if shard.grad is None:
            shard.grad = local
        else:
            shard.grad.add_(local)

    def zero_grad(self, set_to_none=True):
        super().zero_grad(set_to_none=set_to_none)
        for param in self.shards:
            param.grad = None

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("请先执行反向传播，再调用 step()")
        if self.stage == 1:
            # ZeRO-1 每卡保留完整平均梯度，只有本地部分用于更新。
            for param, shard in self.shards.items():
                dist.all_reduce(param.grad)
                param.grad.div_(dist.get_world_size())
                shard.grad = _local(_pad(param.grad.reshape(-1)))
        super().step()
        # 更新后拼回完整参数，下次前向各卡使用相同权重。
        for param, shard in self.shards.items():
            full = _gather(shard)
            param.copy_(full[: param.numel()].view_as(param))


class _GatherWeight(torch.autograd.Function):
    @staticmethod
    def forward(ctx, local):
        return _gather(local)

    @staticmethod
    def backward(ctx, grad):
        return _reduce_scatter(grad)


class ShardedLayer(nn.Module):
    """ZeRO-3 按块做参数分片。用非重入 checkpoint 避免跨层保留完整权重。"""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        params = dict(layer.named_parameters())
        self.shapes = {name: p.shape for name, p in params.items()}
        flat = torch.cat([p.detach().view(-1) for p in params.values()])
        self.local = nn.Parameter(_local(_pad(flat)).clone())
        # 仅保留模块结构。执行时 functional_call 临时填入各参数的视图。
        for name in params:
            parent, _, key = name.rpartition(".")
            delattr(layer.get_submodule(parent), key)

    def unflatten(self, flat):
        weights = {}
        start = 0
        for name, shape in self.shapes.items():
            end = start + shape.numel()
            weights[name] = flat[start:end].view(shape)
            start = end
        return weights

    def _compute(self, x, **kwargs):
        weights = self.unflatten(_GatherWeight.apply(self.local))
        return torch.func.functional_call(self.layer, weights, (x,), kwargs)

    def forward(self, x, **kwargs):
        if self.training and torch.is_grad_enabled():
            return checkpoint(self._compute, x, use_reentrant=False, **kwargs)
        return self._compute(x, **kwargs)


def shard_transformer(model):
    # 按块包装。不能在外面再包一层完整重算。
    if model.recompute != "none":
        raise ValueError("手写 ZeRO-3 自带分块重算，请使用 --recompute none")
    for i, block in enumerate(model.blocks):
        model.blocks[i] = ShardedLayer(block)
    for name in ("token_embedding", "position_embedding", "norm", "lm_head"):
        setattr(model, name, ShardedLayer(getattr(model, name)))
    return model
