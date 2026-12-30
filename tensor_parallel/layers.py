"""按 PyTorch Linear 权重布局 [out_features, in_features] 切分。"""

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .communication import (
    CopyToParallel,
    GatherSequence,
    ReduceFromParallel,
    ReduceScatterSequence,
)


def _shard(param, dim, groups=1):
    world = dist.get_world_size()
    if param.size(dim) % (world * groups):
        raise ValueError("每组线性层的切分维度必须能被进程数整除")
    # QKV 在输出维上依次排列。分别从 Q、K、V 中取相同编号的头。
    pieces = param.detach().chunk(groups, dim=dim)
    parts = [p.chunk(world, dim=dim)[dist.get_rank()] for p in pieces]
    # 独立存储分片，避免视图持有完整参数。
    return nn.Parameter(torch.cat(parts, dim=dim), requires_grad=param.requires_grad)


class ColumnParallelLinear(nn.Module):
    """每卡只计算部分输出特征，保留局部结果供后续行并行层使用。"""

    def __init__(self, linear, *, qkv=False, sequence_parallel=False):
        super().__init__()
        self.sequence_parallel = sequence_parallel
        groups = 3 if qkv else 1
        self.weight = _shard(linear.weight, 0, groups)
        self.bias = None if linear.bias is None else _shard(linear.bias, 0, groups)

    def _project_sequence(self, x):
        full = GatherSequence.apply(x, True)
        return F.linear(full, self.weight, self.bias)

    def forward(self, x):
        if self.sequence_parallel:
            # 反向时重新收集该层输入，避免为权重梯度保留完整序列。
            if self.training and torch.is_grad_enabled():
                return checkpoint(self._project_sequence, x, use_reentrant=False)
            return self._project_sequence(x)
        return F.linear(CopyToParallel.apply(x), self.weight, self.bias)


class RowParallelLinear(nn.Module):
    """输入已按特征切分。各卡局部乘积求和后，只加一次偏置。"""

    def __init__(self, linear, *, sequence_parallel=False):
        super().__init__()
        self.sequence_parallel = sequence_parallel
        self.weight = _shard(linear.weight, 1)
        self.bias = linear.bias

    def forward(self, x):
        partial = F.linear(x, self.weight)
        if self.sequence_parallel:
            out = ReduceScatterSequence.apply(partial)
        else:
            out = ReduceFromParallel.apply(partial)
        if self.bias is None:
            return out
        bias = CopyToParallel.apply(self.bias) if self.sequence_parallel else self.bias
        return out + bias.to(out.dtype)


class SequenceParallelLayerNorm(nn.LayerNorm):
    """每卡只处理本地 token，反向时对复制的权重、偏置梯度求和。"""

    def forward(self, x):
        return F.layer_norm(
            x,
            self.normalized_shape,
            CopyToParallel.apply(self.weight),
            CopyToParallel.apply(self.bias),
            self.eps,
        )
