"""TP 组共同训练同一个批次，Embedding、最终归一化和输出头完整复制。"""

import torch
import torch.distributed as dist

from basic_training.model import Transformer

from .communication import GatherSequence, SplitSequence
from .layers import ColumnParallelLinear, RowParallelLinear, SequenceParallelLayerNorm


class TensorParallelTransformer(Transformer):
    def __init__(self, *, sequence_parallel=False, seed=42, **config):
        if not dist.is_initialized():
            raise RuntimeError("请先初始化 TP 进程组")
        self.sequence_parallel = sequence_parallel
        # 各进程用相同的 CPU 随机序列逐块初始化，切分完一块再创建下一块。
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            torch.random.default_generator.manual_seed(seed)
            super().__init__(**config)

    def _make_block(self, width, heads, hidden):
        world = dist.get_world_size()
        if heads % world or hidden % world:
            raise ValueError("注意力头数和 FFN 隐藏维度都必须能被 TP 进程数整除")
        block = super()._make_block(width, heads, hidden)
        sp = self.sequence_parallel
        block.heads = heads // world
        block.qkv = ColumnParallelLinear(block.qkv, qkv=True, sequence_parallel=sp)
        block.proj = RowParallelLinear(block.proj, sequence_parallel=sp)
        block.ffn[0] = ColumnParallelLinear(block.ffn[0], sequence_parallel=sp)
        block.ffn[2] = RowParallelLinear(block.ffn[2], sequence_parallel=sp)
        if sp:
            block.attn_norm = SequenceParallelLayerNorm(width)
            block.ffn_norm = SequenceParallelLayerNorm(width)
        return block

    def _forward_blocks(self, x):
        if not self.sequence_parallel:
            return super()._forward_blocks(x)
        local = SplitSequence.apply(x)
        local = super()._forward_blocks(local)
        return GatherSequence.apply(local, False)
