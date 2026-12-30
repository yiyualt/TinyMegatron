"""完整专家模型与双进程 EP 对照。"""

import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn import functional as F

from basic_training.train import train_step
from data_parallel.train import global_metrics, shard_batch

from .dispatch import CommunicationTimer
from .grouped import expert_mlp, triton
from .model import ExpertTransformer, MoE


def _network(rank, device, backend):
    config = {
        "vocab_size": 41,
        "max_seq_len": 12,
        "layers": 2,
        "width": 64,
        "heads": 2,
        "hidden": 96,
        "experts": 4,
        "top_k": 2,
        "balance_rate": 0.001,
    }
    ref = ExpertTransformer(**config, parallel=False, backend="loop").to(device)
    model = ExpertTransformer(**config, backend=backend).to(device)
    checks = unittest.TestCase()
    checks.assertEqual(model.parameter_counts(), ref.parameter_counts())
    ref_opt = torch.optim.AdamW(ref.parameters(), lr=3e-4, eps=1e-5)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, eps=1e-5)
    generator = torch.Generator().manual_seed(42)
    cuda = device.type == "cuda"
    for step in range(2):
        data = torch.randint(41, (6, 13), generator=generator).to(device)
        local = shard_batch(data, rank, 2)
        precision = "bf16" if cuda else "fp32"
        expected, n = train_step(
            ref, ref_opt, data, micro_batch_size=2, precision=precision
        )
        loss, count = global_metrics(
            *train_step(model, opt, local, micro_batch_size=2, precision=precision)
        )
        checks.assertEqual(n, count)
        checks.assertEqual(count, 72)
        checks.assertTrue((model.loads.sum(1) == (step + 1) * count * 2).all())
        if cuda:
            torch.testing.assert_close(loss.float(), expected, rtol=0.005, atol=1e-5)
        else:
            torch.testing.assert_close(loss.float(), expected)
            torch.testing.assert_close(model.loads, ref.loads)
        grads, targets = [], []
        for (name, p), (other, q) in zip(
            model.named_parameters(), ref.named_parameters()
        ):
            checks.assertEqual(name, other)

            def shard(t, name=name):
                return (
                    t.chunk(2)[rank] if name.endswith((".ffn.up", ".ffn.down")) else t
                )

            if cuda:
                grads.append(p.grad.flatten())
                targets.append(shard(q.grad).flatten())
            else:
                torch.testing.assert_close(p, shard(q), rtol=1e-4, atol=2e-6)
                torch.testing.assert_close(p.grad, shard(q.grad), rtol=1e-4, atol=2e-6)
                for key in ("exp_avg", "exp_avg_sq"):
                    torch.testing.assert_close(
                        opt.state[p][key], shard(ref_opt.state[q][key])
                    )
        if cuda:
            similarity = F.cosine_similarity(
                torch.cat(grads), torch.cat(targets), dim=0
            )
            checks.assertGreater(similarity.item(), 0.99)
        for block in model.blocks:
            copies = [torch.empty_like(block.ffn.bias) for _ in range(2)]
            dist.all_gather(copies, block.ffn.bias)
            torch.testing.assert_close(*copies)


def _empty_rank(rank, device, backend):
    torch.manual_seed(9)
    layer = MoE(64, 96, 4, 1, rank, 2, backend, CommunicationTimer()).to(device)
    with torch.no_grad():
        layer.router.weight.zero_()
        layer.bias[0] = 1
    x = torch.randn(2, 3, 64, device=device, requires_grad=True)
    with torch.autocast(
        device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
    ):
        out = layer(x)
    out.square().sum().backward()
    checks = unittest.TestCase()
    checks.assertEqual(layer.counts.tolist(), [6, 0, 0, 0])
    checks.assertGreater(x.grad.norm().item(), 0)
    checks.assertGreater(layer.router.weight.grad.norm().item(), 0)
    for p in (layer.up, layer.down):
        checks.assertIsNotNone(p.grad)
        checks.assertEqual(p.grad[1].count_nonzero().item(), 0)
        checks.assertEqual(p.grad[0].count_nonzero().item() > 0, rank == 0)


def _worker(rank, url, cuda):
    torch.set_num_threads(1)
    device = torch.device("cpu")
    if cuda:
        device = torch.device("cuda", rank)
        torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl" if cuda else "gloo",
        rank=rank,
        world_size=2,
        init_method=url,
        timeout=timedelta(seconds=120),
    )
    try:
        backend = "grouped" if cuda else "loop"
        _empty_rank(rank, device, backend)
        _network(rank, device, backend)
    finally:
        dist.destroy_process_group()


class ExpertTests(unittest.TestCase):
    def test_routing(self):
        torch.manual_seed(9)
        model = ExpertTransformer(
            layers=1,
            width=8,
            hidden=16,
            heads=2,
            vocab_size=13,
            max_seq_len=5,
            balance_rate=0.01,
            parallel=False,
        )
        layer = model.blocks[0].ffn
        x = torch.randn(2, 5, 8, requires_grad=True)
        out = layer(x)
        expected = []
        for token in x.flatten(0, 1):
            scores, ids = layer.router(token).topk(2)
            values = [
                F.linear(F.gelu(F.linear(token, layer.up[i])), layer.down[i])
                for i in ids
            ]
            expected.append(scores.softmax(0) @ torch.stack(values))
        torch.testing.assert_close(out, torch.stack(expected).view_as(out))
        layer.counts.copy_(torch.tensor([10, 10, 0, 0]))
        model.finish_grad_sync()
        torch.testing.assert_close(layer.bias, torch.tensor([-0.01, -0.01, 0.01, 0.01]))
        self.assertEqual(layer.counts.sum().item(), 0)
        with self.assertRaises(ValueError):
            ExpertTransformer(experts=2, top_k=3)

    def _spawn(self, cuda):
        with tempfile.TemporaryDirectory() as tmp:
            url = (Path(tmp) / "group").as_uri()
            mp.spawn(_worker, args=(url, cuda), nprocs=2, join=True)

    def test_cpu(self):
        self._spawn(False)

    @unittest.skipUnless(
        triton and torch.cuda.device_count() >= 2 and torch.cuda.is_bf16_supported(),
        "需要 Triton 和两张支持 BF16 的 GPU",
    )
    def test_cuda(self):
        self._spawn(True)

    @unittest.skipUnless(
        triton and torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
        "需要 Triton 和支持 BF16 的 GPU",
    )
    def test_grouped(self):
        torch.manual_seed(7)
        counts = torch.tensor([1, 0, 73, 21], device="cuda")
        inputs = [
            torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            for shape in ((95, 80), (4, 96, 80), (4, 80, 96))
        ]
        grad = torch.randn_like(inputs[0])

        def evaluate(backend):
            y = expert_mlp(*inputs, counts, backend)
            return (y, *torch.autograd.grad(y, inputs, grad))

        for result, ref in zip(evaluate("grouped"), evaluate("loop")):
            error = (result.float() - ref.float()).norm() / ref.float().norm()
            self.assertLess(error.item(), 0.02)
