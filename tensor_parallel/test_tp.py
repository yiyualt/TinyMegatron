"""两个 CPU 进程逐分片对照同一初始权重、相同批次的普通 Transformer。"""

import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from basic_training.model import Transformer
from basic_training.train import train_step

from .model import TensorParallelTransformer

CONFIG = {
    "vocab_size": 23,
    "max_seq_len": 8,
    "layers": 2,
    "width": 16,
    "heads": 4,
    "hidden": 40,
}


def _expected(name, full, rank):
    # 独立按头编号索引 QKV，不依赖实现端的分片函数。
    if ".qkv." in name:
        grouped = full.reshape(3, 4, 4, *full.shape[1:])
        return grouped[:, 2 * rank : 2 * rank + 2].flatten(0, 2)
    if ".ffn.0." in name:
        return full.chunk(2, dim=0)[rank]
    if name.endswith((".proj.weight", ".ffn.2.weight")):
        return full.chunk(2, dim=1)[rank]
    return full


def _check(rank, sp, recompute, precision):
    torch.manual_seed(123)
    ref = Transformer(**CONFIG, recompute=recompute)
    model = TensorParallelTransformer(
        **CONFIG, sequence_parallel=sp, recompute=recompute, seed=123
    )
    checks = unittest.TestCase()
    dense = dict(ref.named_parameters())
    checks.assertEqual(dense.keys(), dict(model.named_parameters()).keys())
    for name, p in model.named_parameters():
        torch.testing.assert_close(
            p, _expected(name, dense[name], rank), rtol=0, atol=0
        )
        checks.assertEqual(p.untyped_storage().nbytes(), p.numel() * p.element_size())

    # 批量为奇数，最后一次梯度累积只处理一条样本。
    tokens = torch.randint(0, CONFIG["vocab_size"], (3, 7))
    seen = {}

    def capture(name):
        def hook(module, args, output):
            seen[name] = tuple(output.shape)

        return hook

    block = model.blocks[0]
    handles = [
        m.register_forward_hook(capture(k))
        for k, m in (
            ("norm", block.attn_norm),
            ("qkv", block.qkv),
            ("ffn", block.ffn[0]),
            ("residual", block),
        )
    ]
    counter = patch.object(dist, "all_reduce", wraps=dist.all_reduce)
    with torch.no_grad(), counter as reduce:
        x = tokens[:, :-1]
        torch.testing.assert_close(model(x), ref(x), atol=1e-6, rtol=1e-5)
        checks.assertEqual(reduce.call_count, 0 if sp else 2 * CONFIG["layers"])
    for handle in handles:
        handle.remove()
    local_shape = (3, 3 if sp else 6, 16)
    checks.assertEqual(
        seen,
        {
            "norm": local_shape,
            "qkv": (3, 6, 24),
            "ffn": (3, 6, 20),
            "residual": local_shape,
        },
    )

    settings = {"lr": 3e-4, "eps": 1e-5}
    opt = torch.optim.AdamW(model.parameters(), **settings)
    ref_opt = torch.optim.AdamW(ref.parameters(), **settings)
    options = {"micro_batch_size": 2, "precision": precision}
    bf16 = precision == "bf16"
    for _ in range(2):
        expected_loss, n = train_step(ref, ref_opt, tokens, **options)
        with counter as reduce:
            loss, count = train_step(model, opt, tokens, **options)
        if not sp and recompute == "none":
            # 每个微批次每层前向、反向各两次 AllReduce。
            checks.assertEqual(reduce.call_count, 2 * CONFIG["layers"] * 4)
        checks.assertEqual(count, n)
        checks.assertEqual(count, 18)
        torch.testing.assert_close(
            loss, expected_loss, rtol=0.01 if bf16 else 1e-5, atol=1e-6
        )
        actual_grads, expected_grads = [], []
        for name, p in model.named_parameters():
            ref_p = dense[name]
            grad = _expected(name, ref_p.grad, rank)
            if bf16:
                actual_grads.append(p.grad.flatten())
                expected_grads.append(grad.flatten())
                continue
            for actual, expected in [
                (p.grad, grad),
                (p, _expected(name, ref_p, rank)),
                *[
                    (
                        opt.state[p][key],
                        _expected(name, ref_opt.state[ref_p][key], rank),
                    )
                    for key in ("exp_avg", "exp_avg_sq")
                ],
            ]:
                torch.testing.assert_close(
                    actual,
                    expected,
                    rtol=1e-4,
                    atol=1e-5,
                    msg=lambda msg, name=name: f"{name} {msg}",
                )
        if bf16:
            similarity = torch.cosine_similarity(
                torch.cat(actual_grads), torch.cat(expected_grads), dim=0
            )
            checks.assertGreater(similarity.item(), 0.99)


def _worker(rank, url):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        for sp in (False, True):
            for recompute in ("none", "selective", "full"):
                for precision in ("fp32", "bf16"):
                    _check(rank, sp, recompute, precision)
        checks = unittest.TestCase()
        for invalid in ({"width": 12, "heads": 3}, {"hidden": 41}):
            with checks.assertRaisesRegex(ValueError, "整除"):
                TensorParallelTransformer(**(CONFIG | invalid))
        with checks.assertRaisesRegex(ValueError, "序列长度"):
            TensorParallelTransformer(**CONFIG, sequence_parallel=True)(
                torch.zeros(2, 5, dtype=torch.long)
            )
    finally:
        dist.destroy_process_group()


class TensorParallelTests(unittest.TestCase):
    def test_two_ranks(self):
        with tempfile.TemporaryDirectory() as temp:
            url = (Path(temp) / "group").as_uri()
            mp.spawn(_worker, args=(url,), nprocs=2, join=True)


if __name__ == "__main__":
    unittest.main()
