"""每个进程只保存本卡的计算图，跨段显式传递激活和输入梯度。"""

import torch
import torch.distributed as dist
from torch.nn import functional as F

from .schedule import plan


def _exchange(model, actions, outgoing, inbox, batches):
    # 每轮按相同顺序提交所有收发，允许两张卡同时向对方发送。
    ops = []
    for action in actions:
        nxt = action.successor(model.stages)
        if nxt is None or nxt.stage == action.stage:
            continue
        src, dst = action.stage % model.world, nxt.stage % model.world
        if model.rank == src:
            ops.append(dist.P2POp(dist.isend, outgoing.detach().contiguous(), dst))
        if model.rank == dst:
            batch = batches[nxt.micro]
            # 残差从 FP32 Embedding 开始累加，BF16 autocast 下段间仍为 FP32。
            shape = (batch.size(0), batch.size(1) - 1, model.width)
            inbox[nxt] = torch.empty(shape, device=batch.device, dtype=torch.float32)
            ops.append(dist.P2POp(dist.irecv, inbox[nxt], src))
    if ops:
        for work in dist.batch_isend_irecv(ops):
            work.wait()


def train_step(
    model, optimizer, tokens, *, micro_batch_size, schedule="1f1b", precision="fp32"
):
    """所有进程传入相同的完整批次。所有微批反向完成后，每卡只更新一次。"""
    if (
        tokens.ndim != 2
        or not tokens.size(0)
        or not 2 <= tokens.size(1) <= model.max_seq_len + 1
    ):
        raise ValueError("tokens 需要非空批次和有效的序列长度")
    if tokens.dtype != torch.long or precision not in ("fp32", "bf16"):
        raise ValueError("输入必须为 long，计算精度必须为 fp32 或 bf16")
    if not isinstance(micro_batch_size, int) or micro_batch_size <= 0:
        raise ValueError("微批量必须为正整数")
    batches = tokens.split(micro_batch_size)
    count = tokens.size(0) * (tokens.size(1) - 1)
    loss_sum = torch.zeros((), device=tokens.device, dtype=torch.float32)
    inbox, saved = {}, {}
    model.train()
    optimizer.zero_grad(set_to_none=True)

    def compute(action):
        stage, micro, backward = action
        key = (stage, micro)
        if backward:
            x, y = saved.pop(key)
            if stage == model.stages - 1:
                y.backward()
            else:
                y.backward(inbox.pop(action))
            return x.grad if stage else None

        batch = batches[micro]
        x = inbox.pop(action).requires_grad_() if stage else batch[:, :-1]
        with torch.autocast(
            tokens.device.type, dtype=torch.bfloat16, enabled=precision == "bf16"
        ):
            y = model(stage, x)
        if stage == model.stages - 1:
            loss = F.cross_entropy(
                y.flatten(0, 1).float(), batch[:, 1:].reshape(-1), reduction="sum"
            )
            loss_sum.add_(loss.detach())
            # 用全局 token 数归一化，兼容最后一个较小的微批。
            y = loss / count
        saved[key] = (x, y)
        return y

    for actions in plan(model.world, len(batches), schedule, model.chunks):
        outgoing = None
        for action in actions:
            if action.stage % model.world == model.rank:
                outgoing = compute(action)
        _exchange(model, actions, outgoing, inbox, batches)
    optimizer.step()
    dist.broadcast(loss_sum, src=model.world - 1)
    return loss_sum / count, count
