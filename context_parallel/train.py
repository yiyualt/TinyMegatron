"""上下文并行训练。每个进程保留完整模型和每条样本的一部分预测位置。"""

import argparse
import os
import time

import torch
import torch.distributed as dist

from basic_training.train import train_step
from data_parallel import TinyDDP
from data_parallel.train import global_metrics

from . import ContextParallelTransformer, shard_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=("contiguous", "zigzag"), default="zigzag")
    parser.add_argument("--layers", type=int, default=22)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--heads", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=16384)
    parser.add_argument("--seq-length", type=int, default=2048)
    parser.add_argument("--global-batch-size", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    parser.add_argument(
        "--recompute", choices=("none", "full", "selective"), default="none"
    )
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--peak-tflops", type=float, help="单卡对应精度的稠密峰值算力")
    args = parser.parse_args()
    if (
        min(args.global_batch_size, args.micro_batch_size, args.steps) <= 0
        or args.warmup_steps < 0
    ):
        parser.error("批量和步数必须为正，预热步数不能为负")
    if args.peak_tflops is not None and args.peak_tflops <= 0:
        parser.error("峰值算力必须为正")
    if int(os.environ.get("WORLD_SIZE", "1")) < 2 or not torch.cuda.is_available():
        parser.error("请用 torchrun 在至少两张 CUDA GPU 上启动")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error("当前 CUDA 设备不支持 BF16")
    dist.init_process_group("nccl")
    try:
        torch.set_float32_matmul_precision("highest")
        rank, world = dist.get_rank(), dist.get_world_size()
        parts = world * (2 if args.layout == "zigzag" else 1)
        if args.seq_length <= 0 or args.seq_length % parts:
            parser.error(f"当前切分要求序列长度是 {parts} 的正整数倍")
        torch.manual_seed(42)
        base = ContextParallelTransformer(
            layout=args.layout,
            layers=args.layers,
            width=args.width,
            heads=args.heads,
            hidden=args.hidden,
            max_seq_len=args.seq_length,
            recompute=args.recompute,
        ).to(device)
        # 各卡的 token 数相等。共享模型的梯度取均值，不重复统计参数。
        model = TinyDDP(base)
        params = sum(p.numel() for p in base.parameters())
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        generator = torch.Generator().manual_seed(42)
        batches = []
        for _ in range(args.warmup_steps + args.steps):
            tokens = torch.randint(
                base.vocab_size,
                (args.global_batch_size, args.seq_length + 1),
                generator=generator,
            )
            inputs, targets = shard_batch(tokens, rank, world, args.layout)
            batches.append((inputs.to(device), targets.to(device)))

        def update(batch):
            inputs, targets = batch
            return train_step(
                model,
                optimizer,
                inputs,
                labels=targets,
                precision=args.precision,
                micro_batch_size=args.micro_batch_size,
            )

        for batch in batches[: args.warmup_steps]:
            update(batch)
        dist.barrier(device_ids=[device.index])
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        count = 0
        start = time.perf_counter()
        for batch in batches[args.warmup_steps :]:
            loss, n = update(batch)
            count += n
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device)
        stats = torch.tensor([elapsed, peak], device=device, dtype=torch.float64)
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        # 每张卡只统计了本地的预测位置。耗时和峰值取最大值，token 数求和。
        loss, _ = global_metrics(loss, n)
        count *= world
        if not torch.isfinite(loss).item():
            raise RuntimeError("最后一步损失非有限值")
        if rank == 0:
            seconds, peak = stats.tolist()
            tps = count / seconds
            result = (
                f"cp={world} layout={args.layout} "
                f"params={params} last_loss={loss.item():.6f} tokens={count} "
                f"max_allocated_per_gpu={peak / 1024**3:.3f} GiB tokens/s={tps:.1f}"
            )
            if args.peak_tflops is not None:
                mfu = 6 * params * tps / (args.peak_tflops * 1e12 * world)
                result += f" MFU={mfu:.2%}"
            print(result)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
