"""先按目标卡和专家排序。返回时逆向交换，恢复原 token 顺序。"""

import torch
import torch.distributed as dist


class CommunicationTimer:
    """在计时区间结束后读取 NCCL 收发的 CUDA 事件。"""

    def __init__(self):
        self.events = []
        self.enabled = False

    def exchange(self, x, send=None, recv=None):
        size = x.size(0) if recv is None else sum(recv)
        y = x.new_empty((size, *x.shape[1:]))
        if self.enabled and x.is_cuda:
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
        dist.all_to_all_single(
            y, x.contiguous(), output_split_sizes=recv, input_split_sizes=send
        )
        if self.enabled and x.is_cuda:
            end.record()
            self.events.append((start, end))
        return y

    def milliseconds(self):
        return sum(a.elapsed_time(b) for a, b in self.events)


class _Exchange(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, send, recv, timer):
        ctx.send, ctx.recv, ctx.timer = send, recv, timer
        return timer.exchange(x, send, recv)

    @staticmethod
    def backward(ctx, dy):
        return ctx.timer.exchange(dy, ctx.recv, ctx.send), None, None, None


def restore(x, order):
    return torch.empty_like(x).index_copy_(0, order, x)


def dispatch(x, counts, world, timer, compute):
    """输入已经按全局专家号排列，先交换计数再按实际行数交换数据。"""
    if world == 1:
        return compute(x, counts)
    sent = counts.view(world, -1)
    received = timer.exchange(sent)
    send, recv = torch.stack([sent.sum(1), received.sum(1)]).tolist()
    incoming = _Exchange.apply(x, send, recv, timer)
    # 数据先按来源卡、再按本地专家号排列。合并同一专家来自各卡的输入。
    ids = torch.arange(sent.size(1), device=x.device).repeat(world)
    expert_ids = torch.repeat_interleave(
        ids, received.flatten(), output_size=incoming.size(0)
    )
    order = expert_ids.argsort(stable=True)
    result = compute(incoming[order], received.sum(0))
    return _Exchange.apply(restore(result, order), recv, send, timer)
