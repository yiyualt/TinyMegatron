"""用相同初始权重对照单进程训练，覆盖不等长微批和交错的跨卡通信。"""

import tempfile
import unittest
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from basic_training.model import Transformer
from basic_training.train import train_step as reference_step

from . import PipelineTransformer, train_step
from .schedule import Action, plan


def _check(schedule, precision, recompute, batch):
    chunks = 2 if schedule == "interleaved" else 1
    config = {
        "vocab_size": 23,
        "max_seq_len": 6,
        "layers": 5,
        "width": 8,
        "heads": 2,
        "hidden": 16,
        "recompute": recompute,
    }
    torch.manual_seed(42)
    ref = Transformer(**config)
    model = PipelineTransformer(**config, chunks=chunks)
    checks = unittest.TestCase()
    params = dict(ref.named_parameters())
    local = dict(model.named_parameters())
    names = [None] * dist.get_world_size()
    dist.all_gather_object(names, list(local))
    checks.assertCountEqual([name for group in names for name in group], list(params))
    for name, p in local.items():
        torch.testing.assert_close(p, params[name], rtol=0, atol=0)
    settings = {"lr": 3e-4, "eps": 1e-5}
    opt = torch.optim.AdamW(model.parameters(), **settings)
    baseline = torch.optim.AdamW(ref.parameters(), **settings)
    opts = {"micro_batch_size": 2, "precision": precision}
    for step in (1, 2):
        tokens = torch.randint(23, (batch, 7))
        expected, n = reference_step(ref, baseline, tokens, **opts)
        loss, count = train_step(model, opt, tokens, schedule=schedule, **opts)
        checks.assertEqual(count, n)
        torch.testing.assert_close(loss, expected)
        for name, p in local.items():
            target = params[name]
            torch.testing.assert_close(p.grad, target.grad)
            torch.testing.assert_close(p, target)
            checks.assertEqual(opt.state[p]["step"].item(), step)
            for key in ("exp_avg", "exp_avg_sq"):
                torch.testing.assert_close(
                    opt.state[p][key], baseline.state[target][key]
                )


def _worker(rank, url):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        for schedule in ("gpipe", "1f1b", "interleaved"):
            _check(schedule, "fp32", "none", 7)
            _check(schedule, "bf16", "selective", 5)
        _check("interleaved", "fp32", "full", 1)
    finally:
        dist.destroy_process_group()


class PipelineTests(unittest.TestCase):
    def test_two_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(
                _worker, args=((Path(tmp) / "group").as_uri(),), nprocs=2, join=True
            )

    def test_dependencies(self):
        for world in (2, 3, 4):
            for micros in (1, 2, 3, 5, 8):
                for schedule, chunks in (
                    ("gpipe", 1),
                    ("1f1b", 1),
                    ("interleaved", 2),
                    ("interleaved", 3),
                ):
                    stages = world * chunks
                    seen = set()
                    for actions in plan(world, micros, schedule, chunks):
                        self.assertEqual(
                            len(actions), len({a.stage % world for a in actions})
                        )
                        for a in actions:
                            self.assertNotIn(a, seen)
                            if a.backward:
                                self.assertIn(Action(a.stage, a.micro, False), seen)
                                if a.stage + 1 < stages:
                                    self.assertIn(
                                        Action(a.stage + 1, a.micro, True), seen
                                    )
                            elif a.stage:
                                self.assertIn(Action(a.stage - 1, a.micro, False), seen)
                        seen.update(actions)
                    self.assertEqual(len(seen), 2 * stages * micros)

    def test_order(self):
        def order(schedule):
            return "".join(
                "B" if a.backward else "F"
                for row in plan(2, 4, schedule)
                for a in row
                if a.stage == 0
            )

        self.assertEqual(order("gpipe"), "FFFFBBBB")
        self.assertEqual(order("1f1b"), "FFBFBFBB")
        with self.assertRaises(ValueError):
            list(plan(2, 4, "interleaved", 1))
