"""用两个本地 CPU 进程验证同步，不依赖 CUDA 或外部数据。"""

import tempfile
import unittest
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel

from basic_training.model import Transformer
from basic_training.train import train_step

from .ddp import TinyDDP
from .train import global_metrics, shard_batch


def _check_updates(rank, bucket_bytes, overlap):
    torch.manual_seed(42)
    reference = Transformer(
        vocab_size=16,
        max_seq_len=4,
        width=16,
        hidden=32,
        heads=2,
        layers=2,
        recompute="selective",
    )
    replica = deepcopy(reference)
    if rank == 1:
        # 检查 rank 0 的权重是否确实广播到了其他进程。
        with torch.no_grad():
            replica.lm_head.weight.zero_()
    tiny = TinyDDP(replica, bucket_bytes=bucket_bytes, overlap=overlap)
    torch.testing.assert_close(replica.lm_head.weight, reference.lm_head.weight)
    official = DistributedDataParallel(deepcopy(reference))
    models = (reference, tiny, official)
    opts = [torch.optim.AdamW(m.parameters(), lr=3e-4, eps=1e-5) for m in models]
    checks = unittest.TestCase()

    # 记录反向传播到达输入层时，已经提交了多少次梯度通信。
    at_embedding = []
    all_reduce = dist.all_reduce

    def record_communication(param):
        at_embedding.append(reduce.call_count)

    replica.token_embedding.weight.register_hook(record_communication)
    for _ in range(2):
        # 每个进程 3 条样本，分为 2 + 1 两个小批次。
        tokens = torch.randint(16, (6, 5))
        local = shard_batch(tokens, rank, 2)
        expected, count = train_step(reference, opts[0], tokens)
        at_embedding.clear()
        with patch.object(dist, "all_reduce", wraps=all_reduce) as reduce:
            loss, n = train_step(tiny, opts[1], local, micro_batch_size=2)
            checks.assertEqual(len(at_embedding), 2)
            checks.assertEqual(at_embedding[0], 0)
            checks.assertEqual(at_embedding[1] > 0, overlap)
            checks.assertEqual(reduce.call_count, len(tiny._buckets))
            for call in reduce.call_args_list:
                checks.assertEqual(call.kwargs["async_op"], overlap)
        if bucket_bytes == 0:
            checks.assertEqual(reduce.call_count, len(list(replica.parameters())))
        elif bucket_bytes == 1024**2:
            checks.assertEqual(reduce.call_count, 1)
        else:
            checks.assertGreater(reduce.call_count, 1)
            checks.assertLess(reduce.call_count, len(list(replica.parameters())))

        official_result = train_step(official, opts[2], local, micro_batch_size=2)
        for model, result in ((tiny, (loss, n)), (official, official_result)):
            mean, total = global_metrics(*result)
            checks.assertEqual(total, count)
            torch.testing.assert_close(mean.float(), expected, rtol=1e-4, atol=1e-5)
            for p, ref in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(p.grad, ref.grad, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(p, ref, rtol=1e-4, atol=1e-5)


def _worker(rank, url):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        for cap, overlap in [(0, False), (1024**2, False), (4096, False), (4096, True)]:
            _check_updates(rank, cap, overlap)
    finally:
        dist.destroy_process_group()


class ParallelTests(unittest.TestCase):
    def test_shards(self):
        tokens = torch.arange(16).reshape(4, 4)
        torch.testing.assert_close(shard_batch(tokens, 0, 2), tokens[:2])
        torch.testing.assert_close(shard_batch(tokens, 1, 2), tokens[2:])
        with self.assertRaises(ValueError):
            shard_batch(tokens[:3], 0, 2)

    @unittest.skipUnless(dist.is_gloo_available(), "需要 Gloo")
    def test_two_ranks(self):
        with tempfile.TemporaryDirectory() as directory:
            url = (Path(directory) / "store").as_uri()
            mp.spawn(_worker, args=(url,), nprocs=2)


if __name__ == "__main__":
    unittest.main()
