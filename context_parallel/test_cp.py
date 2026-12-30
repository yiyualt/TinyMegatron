"""与完整因果注意力对照，检查跨段输出、梯度和参数更新。"""

import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F

from basic_training.model import Transformer
from basic_training.train import train_step
from data_parallel import TinyDDP
from data_parallel.train import global_metrics

from . import ContextParallelTransformer, ring_attention, shard_batch
from .attention import use_flash
from .ring import _pairs


def _attention(rank, world, layout, device):
    # 每段 132 个位置，覆盖普通路径的第二个查询块和非整齐的 FlashAttention 长度。
    length = world * 2 * 132
    torch.manual_seed(7)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    full = [
        torch.randn(2, 2, length, 64, device=device, dtype=dtype, requires_grad=True)
        for _ in range(3)
    ]
    indices = torch.arange(length, device=device)
    if layout == "contiguous":
        indices = indices.chunk(world)[rank]
    else:
        parts = indices.chunk(2 * world)
        indices = torch.cat([parts[rank], parts[-1 - rank]])
    local = [t.detach().index_select(2, indices).requires_grad_() for t in full]
    if device.type == "cuda":
        unittest.TestCase().assertTrue(use_flash(*local))
    ref = F.scaled_dot_product_attention(*full, is_causal=True)
    out = ring_attention(*local, layout)
    grad = torch.randn_like(ref)
    ref.backward(grad)
    out.backward(grad.index_select(2, indices))
    for a, b in zip([out] + [x.grad for x in local], [ref] + [x.grad for x in full]):
        expected = b.index_select(2, indices)
        if dtype == torch.float32:
            torch.testing.assert_close(a, expected, rtol=1e-4, atol=1e-5)
        else:
            error = (a.float() - expected.float()).norm() / expected.float().norm()
            unittest.TestCase().assertLess(error.item(), 0.02)


def _training(rank, world, layout, device, recompute):
    config = {
        "vocab_size": 37,
        "max_seq_len": 12,
        "width": 64,
        "hidden": 128,
        "heads": 2,
        "layers": 2,
        "recompute": recompute,
    }
    torch.manual_seed(42)
    ref = Transformer(**config).to(device)
    base = ContextParallelTransformer(layout=layout, **config).to(device)
    base.load_state_dict(ref.state_dict())
    cp = TinyDDP(base, bucket_bytes=8192)
    opt = torch.optim.AdamW(cp.parameters(), lr=3e-4, eps=1e-5)
    ref_opt = torch.optim.AdamW(ref.parameters(), lr=3e-4, eps=1e-5)
    opts = {
        "micro_batch_size": 2,
        "precision": "bf16" if device.type == "cuda" else "fp32",
    }
    for _ in range(2):
        tokens = torch.randint(37, (3, 13), device=device)
        inputs, labels = shard_batch(tokens, rank, world, layout)
        expected, n = train_step(ref, ref_opt, tokens, **opts)
        loss, count = global_metrics(
            *train_step(cp, opt, inputs, labels=labels, **opts)
        )
        checks = unittest.TestCase()
        checks.assertEqual(count, n)
        if device.type == "cuda":
            torch.testing.assert_close(loss.float(), expected, rtol=0.01, atol=1e-4)

            def grads(model):
                return torch.cat([p.grad.flatten() for p in model.parameters()])

            checks.assertGreater(
                F.cosine_similarity(grads(ref), grads(base), dim=0).item(), 0.99
            )
        else:
            torch.testing.assert_close(loss.float(), expected)
            for p, q in zip(base.parameters(), ref.parameters()):
                torch.testing.assert_close(p.grad, q.grad, rtol=1e-4, atol=1e-6)
                torch.testing.assert_close(p, q, rtol=1e-4, atol=1e-6)
                for key in ("exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(opt.state[p][key], ref_opt.state[q][key])


def _worker(rank, world, url, backend):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    if backend == "nccl":
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
    dist.init_process_group(
        backend,
        rank=rank,
        world_size=world,
        init_method=url,
        timeout=timedelta(seconds=60),
    )
    try:
        for layout in ("contiguous", "zigzag"):
            _attention(rank, world, layout, device)
            if world == 2:
                for mode in ("none", "selective", "full"):
                    _training(rank, world, layout, device, mode)
    finally:
        dist.destroy_process_group()


class ContextTests(unittest.TestCase):
    def test_targets(self):
        tokens = torch.arange(9).view(1, -1)
        x, y = shard_batch(tokens, 0, 2)
        self.assertEqual(x.tolist(), [[0, 1, 6, 7]])
        self.assertEqual(y.tolist(), [[1, 2, 7, 8]])
        with self.assertRaises(ValueError):
            shard_batch(tokens[:, :7], 0, 2)
        with self.assertRaises(ValueError):
            shard_batch(tokens, 0, 2, "unknown")

    def test_causal_work(self):
        # 第 i 个查询能访问 i+1 个键。按实际调度的块统计每卡可见的查询、键对。
        for world in (2, 3, 4):
            length = 24
            for layout in ("contiguous", "zigzag"):
                work = []
                for rank in range(world):
                    total = 0
                    for owner in range(world):
                        for a, b, causal in _pairs(
                            rank, owner, world, layout, length // world
                        ):
                            rows = a.stop - a.start
                            total += (
                                rows * (rows + 1) // 2
                                if causal
                                else rows * (b.stop - b.start)
                            )
                    work.append(total)
                self.assertEqual(sum(work), length * (length + 1) // 2)
                if layout == "zigzag":
                    self.assertEqual(min(work), max(work))
                else:
                    self.assertLess(work[0], work[-1])

    def _spawn(self, world, backend):
        with tempfile.TemporaryDirectory() as tmp:
            url = (Path(tmp) / "group").as_uri()
            mp.spawn(_worker, args=(world, url, backend), nprocs=world, join=True)

    def test_cpu(self):
        self._spawn(2, "gloo")

    def test_three_ranks(self):
        self._spawn(3, "gloo")

    @unittest.skipUnless(
        torch.cuda.device_count() >= 2
        and torch.cuda.is_bf16_supported()
        and torch.backends.cuda.is_flash_attention_available(),
        "需要两张支持 BF16 和 FlashAttention 的 CUDA 卡",
    )
    def test_cuda(self):
        self._spawn(2, "nccl")
