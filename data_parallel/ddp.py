"""单进程单设备，使用默认进程组同步稠密 Transformer 的梯度。"""

from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch import nn


def _make_buckets(parameters, cap_bytes):
    # 反向传播通常从最后一层开始。超出容量的单个参数独占一个桶。
    buckets = []
    size = 0
    for param in reversed(parameters):
        nbytes = param.numel() * param.element_size()
        if not buckets or size + nbytes > cap_bytes:
            buckets.append([])
            size = 0
        buckets[-1].append(param)
        size += nbytes
    return buckets


class TinyDDP(nn.Module):
    """同构模型、等量 token、每步使用全部可训练参数。需要 PyTorch 2.1+。"""

    def __init__(
        self,
        module: nn.Module,
        *,
        bucket_bytes: int = 25 * 1024**2,
        overlap: bool = True,
    ):
        super().__init__()
        if not dist.is_initialized():
            raise RuntimeError("请先调用 torch.distributed.init_process_group")
        if bucket_bytes < 0:
            raise ValueError("bucket_bytes 必须非负")
        params = [p for p in module.parameters() if p.requires_grad]
        if len({(p.device, p.dtype) for p in params}) != 1:
            raise ValueError("需要同一设备、同一精度的可训练参数")

        self.module = module
        self.world_size = dist.get_world_size()
        self.overlap = overlap
        self._sync = True
        self._buckets = _make_buckets(params, bucket_bytes)
        self._remaining = [len(bucket) for bucket in self._buckets]
        self._bucket_index = {
            param: i for i, bucket in enumerate(self._buckets) for param in bucket
        }
        self._pending = []

        # 各副本从同一组权重和缓冲区开始训练。
        with torch.no_grad():
            for tensor in (*module.parameters(), *module.buffers()):
                dist.broadcast(tensor, src=0)
        for param in params:
            param.register_post_accumulate_grad_hook(self._on_gradient)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    @contextmanager
    def no_sync(self):
        """小批次仍累积到 .grad，暂不提交通信。"""
        previous = self._sync
        self._sync = False
        try:
            yield
        finally:
            self._sync = previous

    def _on_gradient(self, param):
        if not self._sync:
            return
        self._remaining[self._bucket_index[param]] -= 1
        if self.overlap:
            self._reduce_ready_buckets()

    def _reduce_ready_buckets(self):
        # 各进程的钩子触发顺序可以不同，AllReduce 的提交顺序必须相同。
        while len(self._pending) < len(self._buckets):
            index = len(self._pending)
            if self._remaining[index] != 0:
                break
            bucket = self._buckets[index]
            flat = torch.cat([p.grad.reshape(-1) for p in bucket])
            work = dist.all_reduce(flat, op=dist.ReduceOp.SUM, async_op=self.overlap)
            self._pending.append((work, flat))

    @torch.no_grad()
    def finish_grad_sync(self):
        """反向结束后等待通信，写回平均梯度，之后才可更新参数。"""
        self._reduce_ready_buckets()
        if len(self._pending) != len(self._buckets):
            raise RuntimeError("存在未产生梯度的参数，请确认最后一次反向已启用同步")
        for bucket, (work, flat) in zip(self._buckets, self._pending):
            if work is not None:
                work.wait()
            flat.div_(self.world_size)
            offset = 0
            for param in bucket:
                end = offset + param.numel()
                param.grad.copy_(flat[offset:end].view_as(param))
                offset = end
        self._pending.clear()
        self._remaining = [len(bucket) for bucket in self._buckets]
