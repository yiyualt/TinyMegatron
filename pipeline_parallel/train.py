"""用 torchrun 启动流水线训练。每进程持有一个或多个逻辑段。"""

import argparse
import os
import time

import torch
import torch.distributed as dist

from . import PipelineTransformer, train_step


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--schedule", choices=("gpipe", "1f1b", "interleaved"), default="1f1b"
    )
    parser.add_argument("--chunks", type=int, help="交错调度每卡段数，默认 2")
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
    interleaved = args.schedule == "interleaved"
    chunks = args.chunks if args.chunks is not None else (2 if interleaved else 1)
    if chunks < 1 or (chunks > 1) != interleaved:
        parser.error("仅交错调度使用每卡多段")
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
        model = PipelineTransformer(
            layers=args.layers,
            width=args.width,
            heads=args.heads,
            hidden=args.hidden,
            max_seq_len=args.seq_length,
            recompute=args.recompute,
            chunks=chunks,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        # 每个参数只在一张卡上。首次集合通信使所有 rank 在点对点通信前加入组。
        params = torch.tensor(sum(p.numel() for p in model.parameters()), device=device)
        dist.all_reduce(params)
        generator = torch.Generator().manual_seed(42)
        batches = [
            torch.randint(
                model.vocab_size,
                (args.global_batch_size, args.seq_length + 1),
                generator=generator,
            ).to(device)
            for _ in range(args.warmup_steps + args.steps)
        ]

        def update(batch):
            return train_step(
                model,
                optimizer,
                batch,
                schedule=args.schedule,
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
        if not torch.isfinite(loss).item():
            raise RuntimeError("最后一步损失非有限值")
        if model.rank == 0:
            seconds, peak = stats.tolist()
            tps = count / seconds
            result = (
                f"pp={model.world} schedule={args.schedule} chunks={chunks} "
                f"params={params.item()} last_loss={loss.item():.6f} tokens={count} "
                f"max_allocated_per_gpu={peak / 1024**3:.3f} GiB tokens/s={tps:.1f}"
            )
            if args.peak_tflops is not None:
                mfu = 6 * params.item() * tps / (args.peak_tflops * 1e12 * model.world)
                result += f" MFU={mfu:.2%}"
            print(result)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
