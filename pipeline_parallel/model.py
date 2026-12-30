"""按连续的 Transformer 层划分流水线。逻辑段 s 放在进程 s % world 上。"""

import torch
import torch.distributed as dist
from torch import nn

from basic_training.model import Transformer


class PipelineTransformer(Transformer):
    def __init__(self, *, layers=8, width=512, chunks=1, seed=42, **config):
        self.rank = dist.get_rank()
        self.world = dist.get_world_size()
        self.chunks = chunks
        self.stages = chunks * self.world
        if self.world < 2 or chunks < 1 or layers < self.stages:
            raise ValueError("流水线需要至少两个进程，每个逻辑段至少包含一层")
        self.width = width
        size, extra = divmod(layers, self.stages)
        self.cuts = [s * size + min(s, extra) for s in range(self.stages + 1)]
        self._owners = (
            s % self.world
            for s in range(self.stages)
            for _ in range(self.cuts[s], self.cuts[s + 1])
        )
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            super().__init__(layers=layers, width=width, **config)
        del self._owners
        if self.rank != 0:
            self.token_embedding = self.position_embedding = None
        if self.rank != self.world - 1:
            self.norm = self.lm_head = None

    def _make_block(self, width, heads, hidden):
        # 按单卡的随机数顺序逐层初始化。非本卡层只保留编号，不保留参数。
        block = super()._make_block(width, heads, hidden)
        return block if next(self._owners) == self.rank else nn.Identity()

    def forward(self, stage, x):
        if not 0 <= stage < self.stages or stage % self.world != self.rank:
            raise ValueError("当前进程不持有该段")
        if stage == 0:
            positions = torch.arange(x.size(1), device=x.device)
            x = self.token_embedding(x) + self.position_embedding(positions)
        indices = range(self.cuts[stage], self.cuts[stage + 1])
        x = self._forward_blocks(x, (self.blocks[i] for i in indices))
        if stage == self.stages - 1:
            x = self.lm_head(self.norm(x))
        return x
