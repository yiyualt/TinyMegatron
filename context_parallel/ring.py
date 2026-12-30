"""Q 留在本卡，K、V 沿环传递。反向时各卡累加同一份 K、V 的梯度。"""

import torch
import torch.distributed as dist

from .attention import backward_block, forward_block, use_flash
from .partition import segments


def _rotate(tensor, rank, world):
    if world == 1:
        return tensor
    received = torch.empty_like(tensor)
    ops = [
        dist.P2POp(dist.isend, tensor, (rank + 1) % world),
        dist.P2POp(dist.irecv, received, (rank - 1) % world),
    ]
    for work in dist.batch_isend_irecv(ops):
        work.wait()
    return received


def _pairs(rank, owner, world, layout, length):
    queries = segments(rank, world, layout)
    keys = segments(owner, world, layout)
    size = length // len(queries)
    for i, query in enumerate(queries):
        for j, key in enumerate(keys):
            # 较早的段全部可见，同一段只看当前位置及之前，未来的段直接跳过。
            if key <= query:
                yield (
                    slice(i * size, (i + 1) * size),
                    slice(j * size, (j + 1) * size),
                    key == query,
                )


class _RingAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, layout):
        rank, world = dist.get_rank(), dist.get_world_size()
        flash = use_flash(q, k, v)
        kv = torch.stack((k, v))
        out = torch.zeros_like(q, dtype=torch.float32)
        lse = torch.full(q.shape[:-1], -torch.inf, device=q.device, dtype=torch.float32)
        for hop in range(world):
            owner = (rank - hop) % world
            for a, b, causal in _pairs(rank, owner, world, layout, q.size(2)):
                part, log_z, aux = forward_block(
                    q[:, :, a], kv[0, :, :, b], kv[1, :, :, b], causal, flash
                )
                # 按各段 softmax 分母加权，不能直接平均分段结果。
                total = torch.logaddexp(lse[:, :, a], log_z)
                weight = (log_z - total).exp().unsqueeze(-1)
                out[:, :, a].lerp_(part, weight)
                lse[:, :, a] = total
            if hop + 1 < world:
                kv = _rotate(kv, rank, world)
        out = out.to(q.dtype)
        ctx.save_for_backward(q, k, v, out, lse)
        ctx.layout, ctx.aux = layout, aux
        return out

    @staticmethod
    def backward(ctx, dy):
        q, k, v, out, lse = ctx.saved_tensors
        rank, world = dist.get_rank(), dist.get_world_size()
        dq = torch.zeros_like(q, dtype=torch.float32)
        kv = torch.stack((k, v))
        dkv = torch.zeros_like(kv, dtype=torch.float32)
        dy = dy.contiguous()
        for hop in range(world):
            owner = (rank - hop) % world
            for a, b, causal in _pairs(rank, owner, world, ctx.layout, q.size(2)):
                gq, gk, gv = backward_block(
                    q[:, :, a],
                    kv[0, :, :, b],
                    kv[1, :, :, b],
                    dy[:, :, a],
                    out[:, :, a],
                    lse[:, :, a],
                    causal,
                    ctx.aux,
                )
                dq[:, :, a].add_(gq)
                dkv[0, :, :, b].add_(gk)
                dkv[1, :, :, b].add_(gv)
            if hop + 1 < world:
                kv = _rotate(kv, rank, world)
            # 最后一次传递把累加后的梯度送回 K、V 的原持有者。
            dkv = _rotate(dkv, rank, world)
        return dq.to(q.dtype), dkv[0].to(k.dtype), dkv[1].to(v.dtype), None


def ring_attention(q, k, v, layout="zigzag"):
    """输入为每卡的 [batch, heads, local_length, head_dim]。"""
    pieces = len(segments(dist.get_rank(), dist.get_world_size(), layout))
    if (
        q.ndim != 4
        or q.shape != k.shape
        or q.shape != v.shape
        or q.size(2) == 0
        or q.size(2) % pieces
    ):
        raise ValueError("Q、K、V 必须同形状，且本地序列能均分成完整的段")
    with torch.autocast(q.device.type, enabled=False):
        return _RingAttention.apply(q, k, v, layout)
