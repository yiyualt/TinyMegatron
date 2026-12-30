"""同一组进程保留完整模型，每卡只处理本地 token。"""

import torch.distributed as dist

from basic_training.model import Transformer, TransformerBlock

from .partition import local_positions, segments
from .ring import ring_attention


class ContextBlock(TransformerBlock):
    def __init__(self, width, heads, hidden, layout):
        super().__init__(width, heads, hidden)
        self.layout = layout

    def _attention(self, q, k, v):
        return ring_attention(q, k, v, self.layout)


class ContextParallelTransformer(Transformer):
    def __init__(self, *, layout="zigzag", **config):
        self.layout = layout
        self.world = dist.get_world_size()
        self.ids = segments(dist.get_rank(), self.world, layout)
        super().__init__(**config)

    def _make_block(self, width, heads, hidden):
        return ContextBlock(width, heads, hidden, self.layout)

    def _positions(self, inputs):
        length = inputs.size(1)
        if length * self.world > self.max_seq_len:
            raise ValueError("序列长度超过位置编码上限")
        return local_positions(length, self.ids, inputs.device)
