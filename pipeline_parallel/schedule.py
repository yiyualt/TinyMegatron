"""先确定每张卡上的计算顺序，再用跨卡依赖生成一致的收发顺序。"""

from collections import deque
from typing import NamedTuple


class Action(NamedTuple):
    stage: int
    micro: int
    backward: bool

    def successor(self, stages):
        """前向到末段后开始反向，反向到首段后结束。"""
        if self.backward:
            return Action(self.stage - 1, self.micro, True) if self.stage else None
        if self.stage == stages - 1:
            return Action(self.stage, self.micro, True)
        return Action(self.stage + 1, self.micro, False)


def _order(rank, world, micros, chunks, schedule):
    # 交错时每卡持有多个不相邻的段。每组微批先走浅层，反向顺序相反。
    forward, backward = [], []
    for start in range(0, micros, world):
        for chunk in range(chunks):
            for micro in range(start, start + world):
                forward.append(Action(chunk * world + rank, micro, False))
                backward.append(
                    Action((chunks - 1 - chunk) * world + rank, micro, True)
                )

    if schedule == "gpipe":
        warmup = len(forward)
    elif schedule == "1f1b":
        warmup = world - 1 - rank
    else:
        # 后续虚拟段要等前一段经过整个进程组，再开始交错前反向。
        warmup = 2 * (world - 1 - rank) + (chunks - 1) * world
    warmup = min(warmup, len(forward))
    order = forward[:warmup]
    for fwd, bwd in zip(forward[warmup:], backward):
        order.extend((fwd, bwd))
    order.extend(backward[len(forward) - warmup :])
    # 先排完整组再去掉占位，尾组不足 world 个微批时也保持各段的依赖顺序。
    return deque(action for action in order if action.micro < micros)


def plan(world, micros, schedule, chunks=1):
    """每轮一个或多个 GPU 各计算一次，随后交换该轮产生的激活或梯度。"""
    if min(world, micros, chunks) <= 0:
        raise ValueError("进程数、微批数、每卡段数必须为正")
    if schedule not in ("gpipe", "1f1b", "interleaved"):
        raise ValueError("未知的流水线调度")
    if (schedule == "interleaved") != (chunks > 1):
        raise ValueError("交错调度需要每卡多段，其他调度需要每卡一段")

    queues = [_order(r, world, micros, chunks, schedule) for r in range(world)]
    ready = {Action(0, i, False) for i in range(micros)}
    while any(queues):
        actions = [q.popleft() for q in queues if q and q[0] in ready]
        if not actions:
            raise RuntimeError("流水线调度存在循环依赖")
        for action in actions:
            ready.remove(action)
            nxt = action.successor(world * chunks)
            if nxt is not None:
                ready.add(nxt)
        yield actions
