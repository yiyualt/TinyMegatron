"""默认进程组内的 TP 通信。张量的前三维为 [batch, sequence, hidden]。"""

import torch
import torch.distributed as dist


def sum_across_ranks(x):
    # 梯度可能是视图或被其他分支复用，不能直接原地修改。
    result = x.clone(memory_format=torch.contiguous_format)
    dist.all_reduce(result)
    return result


class CopyToParallel(torch.autograd.Function):
    """列并行的输入在各卡相同，反向时相加各输出分片对输入的梯度。"""

    @staticmethod
    def forward(ctx, x):
        return x

    @staticmethod
    def backward(ctx, grad):
        return sum_across_ranks(grad)


class ReduceFromParallel(torch.autograd.Function):
    """行并行的局部结果相加。各卡计算相同的损失，反向无需再次求和。"""

    @staticmethod
    def forward(ctx, x):
        return sum_across_ranks(x)

    @staticmethod
    def backward(ctx, grad):
        return grad


def _split(x):
    world = dist.get_world_size()
    if x.size(1) % world:
        raise ValueError("SP 要求序列长度能被进程数整除")
    part = x.chunk(world, dim=1)[dist.get_rank()]
    return part.clone(memory_format=torch.contiguous_format)


def _gather(x):
    # 集合通信沿第一维拼接，先把序列维移到最前面。
    seq = x.transpose(0, 1).contiguous()
    full = seq.new_empty(seq.size(0) * dist.get_world_size(), *seq.shape[1:])
    dist.all_gather_into_tensor(full, seq)
    return full.transpose(0, 1)


def _reduce_scatter(x):
    seq = x.transpose(0, 1).contiguous()
    part = seq.new_empty(seq.size(0) // dist.get_world_size(), *seq.shape[1:])
    dist.reduce_scatter_tensor(part, seq)
    return part.transpose(0, 1)


class SplitSequence(torch.autograd.Function):
    """复制的 Embedding 输出进入 SP 时切分，反向还原各位置梯度。"""

    @staticmethod
    def forward(ctx, x):
        return _split(x)

    @staticmethod
    def backward(ctx, grad):
        return _gather(grad)


class GatherSequence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, reduce_backward):
        ctx.reduce_backward = reduce_backward
        return _gather(x)

    @staticmethod
    def backward(ctx, grad):
        # 列并行的各卡梯度需要求和，复制的输出头只需取本卡序列区间。
        local = _reduce_scatter(grad) if ctx.reduce_backward else _split(grad)
        return local, None


class ReduceScatterSequence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return _reduce_scatter(x)

    @staticmethod
    def backward(ctx, grad):
        return _gather(grad)
