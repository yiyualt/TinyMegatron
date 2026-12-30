"""输入、标签、位置编码和因果掩码共用同一组全局段号。"""

import torch


def segments(rank, world, layout):
    if not 0 <= rank < world:
        raise ValueError("进程编号越界")
    if layout == "contiguous":
        return (rank,)
    if layout == "zigzag":
        return (rank, 2 * world - 1 - rank)
    raise ValueError("layout 必须为 contiguous 或 zigzag")


def local_positions(length, ids, device):
    if length <= 0 or length % len(ids):
        raise ValueError("本地序列不能均分为完整的段")
    size = length // len(ids)
    return torch.cat(
        [torch.arange(i * size, (i + 1) * size, device=device) for i in ids]
    )


def shard_batch(tokens, rank, world, layout="zigzag"):
    """先在完整序列上对齐下一 token，再切分。首尾两段之间没有预测关系。"""
    ids = segments(rank, world, layout)
    parts = world * len(ids)
    if tokens.ndim != 2 or tokens.size(1) < 2 or (tokens.size(1) - 1) % parts:
        raise ValueError(f"预测序列长度必须是 {parts} 的正整数倍")
    indices = local_positions((tokens.size(1) - 1) // world, ids, tokens.device)
    return tokens.index_select(1, indices), tokens.index_select(1, indices + 1)
