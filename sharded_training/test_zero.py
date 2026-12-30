"""双进程 CPU 对照整批训练，验证每个阶段的参数、梯度、AdamW 状态。"""

import tempfile
import unittest
from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from basic_training.model import Transformer
from basic_training.train import train_step
from data_parallel import TinyDDP
from data_parallel.train import global_metrics, shard_batch

from .train import prepare
from .zero import ShardedLayer


def _rebuild(local):
    parts = [torch.empty_like(local) for _ in range(dist.get_world_size())]
    dist.all_gather(parts, local.detach())
    return torch.cat(parts)


def _check(rank, mode, precision):
    torch.manual_seed(42)
    # 奇数词表和模型宽度让部分参数需要尾部补齐。
    ref = Transformer(
        vocab_size=13, max_seq_len=5, layers=2, width=9, heads=3, hidden=17
    )
    candidate = deepcopy(ref)
    if rank:
        with torch.no_grad():
            candidate.token_embedding.weight.zero_()
    settings = {"lr": 3e-4, "eps": 1e-5}
    # FP32 对照单进程，BF16 对照相同分批方式的 TinyDDP，固定低精度归约顺序。
    baseline = TinyDDP(ref) if precision == "bf16" else ref
    opt = torch.optim.AdamW(baseline.parameters(), **settings)
    model, sharded = prepare(candidate, mode, **settings)
    checks = unittest.TestCase()
    reference_size = sum(p.numel() for p in ref.parameters())
    tol = {"rtol": 1e-4, "atol": 1e-5}
    for _ in range(2):
        tokens = torch.randint(13, (6, 6))
        local = shard_batch(tokens, rank, 2)
        if precision == "bf16":
            expected, n = global_metrics(
                *train_step(
                    baseline, opt, local, micro_batch_size=2, precision=precision
                )
            )
        else:
            expected, n = train_step(baseline, opt, tokens)
        loss, count = train_step(
            model,
            sharded,
            local,
            micro_batch_size=2,
            precision=precision,
        )
        mean, total = global_metrics(loss, count)
        checks.assertEqual(total, n)
        torch.testing.assert_close(mean.float(), expected.float(), **tol)
        local_size = sum(p.numel() for p in sharded.state)
        checks.assertLess(local_size, reference_size)
        checks.assertGreaterEqual(2 * local_size, reference_size)
        checks.assertLess(2 * local_size - reference_size, len(sharded.state) + 1)

        def values(p, optimizer):
            state = optimizer.state[p]
            return p, p.grad, state["exp_avg"], state["exp_avg_sq"]

        actual = {}
        if mode == "zero3":
            checks.assertEqual(sum(p.numel() for p in model.parameters()), local_size)
            for prefix, layer in model.named_modules():
                if isinstance(layer, ShardedLayer):
                    tensors = [
                        layer.unflatten(_rebuild(v))
                        for v in values(layer.local, sharded)
                    ]
                    for name in layer.shapes:
                        actual[f"{prefix}.{name}"] = [t[name] for t in tensors]
        else:
            for name, p in model.named_parameters():
                shard = sharded.shards[p]
                if mode == "zero2":
                    checks.assertIsNone(p.grad)
                else:
                    torch.testing.assert_close(
                        p.grad, dict(ref.named_parameters())[name].grad, **tol
                    )
                actual[name] = [p] + [
                    _rebuild(v)[: p.numel()].view_as(p)
                    for v in values(shard, sharded)[1:]
                ]
        for name, p in ref.named_parameters():
            for value, target in zip(actual[name], values(p, opt)):
                torch.testing.assert_close(
                    value,
                    target,
                    **tol,
                    msg=lambda msg, name=name: f"{mode} {precision} {name}: {msg}",
                )


def _check_native(rank):
    # PyTorch 的 FSDP2 CPU 支持取决于版本。用可用的 CPU 实现检查官方对照入口。
    torch.manual_seed(1)
    ref = Transformer(
        vocab_size=16, max_seq_len=4, layers=2, width=16, heads=2, hidden=32
    )
    model, opt = prepare(deepcopy(ref), "fsdp", prefetch=True, lr=3e-4, eps=1e-5)
    tokens = torch.randint(16, (8, 5))
    train_step(ref, torch.optim.AdamW(ref.parameters(), lr=3e-4, eps=1e-5), tokens)
    train_step(model, opt, shard_batch(tokens, rank, 2), micro_batch_size=2)
    for param, expected in zip(model.parameters(), ref.parameters()):
        torch.testing.assert_close(param.full_tensor(), expected, atol=1e-5, rtol=1e-4)


def _worker(rank, url):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=40)
    )
    try:
        for mode in ("zero1", "zero2", "zero3"):
            _check(rank, mode, "fp32")
            _check(rank, mode, "bf16")
        if tuple(map(int, torch.__version__.split(".")[:2])) >= (2, 11):
            _check_native(rank)
    finally:
        dist.destroy_process_group()


class ShardingTests(unittest.TestCase):
    @unittest.skipUnless(dist.is_gloo_available(), "需要 Gloo")
    def test_two_ranks(self):
        with tempfile.TemporaryDirectory() as path:
            mp.spawn(_worker, args=((Path(path) / "store").as_uri(),), nprocs=2)
