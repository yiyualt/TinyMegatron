"""用 torchrun 启动纯 TP 训练，所有进程共享一批样本。"""

import argparse
import os
import time

import torch
import torch.distributed as dist

from basic_training.model import Transformer
from basic_training.train import train_step

from .model import TensorParallelTransformer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-parallel", action="store_true")
    parser.add_argument("--layers", type=int, default=8)
    parser.add_argument("--width", type=int, default=2048)
    parser.add_argument("--heads", type=int, default=32)
    parser.add_argument("--hidden", type=int, default=8192)
    parser.add_argument("--seq-length", type=int, default=2048)
    parser.add_argument("--global-batch-size", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument(
        "--recompute", choices=("none", "full", "selective"), default="none"
    )
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument(
        "--peak-tflops", type=float, help="单卡对应精度的稠密峰值算力，用于估算 MFU"
    )
    args = parser.parse_args()
    if (
        min(args.steps, args.global_batch_size, args.micro_batch_size) <= 0
        or args.warmup_steps < 0
    ):
        parser.error("批量和计时步数必须为正，预热步数不能为负")
    if args.peak_tflops is not None and args.peak_tflops <= 0:
        parser.error("峰值算力必须为正")
    if "LOCAL_RANK" not in os.environ or not torch.cuda.is_available():
        parser.error("请使用 torchrun 在 CUDA 环境中启动")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error("当前 CUDA 设备不支持 BF16")
    dist.init_process_group("nccl")
    try:
        config = {
            "layers": args.layers,
            "width": args.width,
            "heads": args.heads,
            "hidden": args.hidden,
            "max_seq_len": args.seq_length,
            "recompute": args.recompute,
        }
        torch.set_float32_matmul_precision("highest")
        model = TensorParallelTransformer(
            **config, sequence_parallel=args.sequence_parallel
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        # 每个进程使用相同种子生成完整批次，提前搬到 GPU，计时只覆盖训练。
        generator = torch.Generator().manual_seed(42)
        batches = [
            torch.randint(
                model.vocab_size,
                (args.global_batch_size, args.seq_length + 1),
                generator=generator,
            ).to(device)
            for _ in range(args.warmup_steps + args.steps)
        ]

        def update(tokens):
            return train_step(
                model,
                optimizer,
                tokens,
                micro_batch_size=args.micro_batch_size,
                precision=args.precision,
            )

        for batch in batches[: args.warmup_steps]:
            update(batch)
        dist.barrier(device_ids=[device.index])
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        count = 0
        start = time.perf_counter()
        for batch in batches[args.warmup_steps :]:
            loss, tokens = update(batch)
            count += tokens
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device)
        stats = torch.tensor([elapsed, peak], device=device, dtype=torch.float64)
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        if dist.get_rank() == 0:
            seconds, peak = stats.tolist()
            tps = count / seconds
            result = (
                f"tp={dist.get_world_size()} sp={args.sequence_parallel} "
                f"last_loss={loss.item():.6f} tokens={count} "
                f"max_allocated_per_gpu={peak / 1e9:.3f} GB tokens/s={tps:.1f}"
            )
            if args.peak_tflops is not None:
                # 按原始模型计数，避免重复计入各卡复制的参数。
                with torch.device("meta"):
                    params = sum(p.numel() for p in Transformer(**config).parameters())
                mfu = (
                    6 * params * tps / (args.peak_tflops * 1e12 * dist.get_world_size())
                )
                result += f" MFU={mfu:.2%}"
            print(result)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
