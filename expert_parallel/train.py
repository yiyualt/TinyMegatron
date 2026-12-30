"""单卡 MoE 和多卡专家并行。各进程处理不同的样本。"""

import argparse
import os
import time

import torch
import torch.distributed as dist

from basic_training.train import train_step
from data_parallel.train import global_metrics, shard_batch

from .grouped import triton
from .model import ExpertTransformer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experts", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument(
        "--backend", choices=("loop", "grouped", "auto"), default="auto"
    )
    parser.add_argument(
        "--balance-rate",
        type=float,
        default=0.0,
        help="每步对专家选择偏置的调整幅度，0 表示关闭",
    )
    parser.add_argument("--layers", type=int, default=22)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--heads", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=4096, help="每个专家的中间层宽度")
    parser.add_argument("--seq-length", type=int, default=2048)
    parser.add_argument("--global-batch-size", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    parser.add_argument("--recompute", choices=("none", "selective"), default="none")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--peak-tflops", type=float)
    args = parser.parse_args()
    if (
        min(args.global_batch_size, args.micro_batch_size, args.steps) <= 0
        or args.warmup_steps < 0
    ):
        parser.error("批量和步数必须为正，预热步数不能为负")
    if args.peak_tflops is not None and args.peak_tflops <= 0:
        parser.error("峰值算力必须为正")
    if "LOCAL_RANK" not in os.environ or not torch.cuda.is_available():
        parser.error("请用 torchrun 在 CUDA 环境中启动")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error("当前 CUDA 设备不支持 BF16")
    grouped = triton is not None and args.precision == "bf16"
    if args.backend == "grouped" and not grouped:
        parser.error("grouped 需要安装 Triton 并使用 BF16")
    backend = (
        ("grouped" if grouped else "loop") if args.backend == "auto" else args.backend
    )
    dist.init_process_group("nccl")
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        if args.global_batch_size % world:
            parser.error("全局批量必须能被卡数整除")
        torch.set_float32_matmul_precision("highest")
        model = ExpertTransformer(
            layers=args.layers,
            width=args.width,
            heads=args.heads,
            hidden=args.hidden,
            max_seq_len=args.seq_length,
            recompute=args.recompute,
            experts=args.experts,
            top_k=args.top_k,
            balance_rate=args.balance_rate,
            backend=backend,
        ).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        generator = torch.Generator().manual_seed(42)
        batches = []
        for _ in range(args.warmup_steps + args.steps):
            tokens = torch.randint(
                model.vocab_size,
                (args.global_batch_size, args.seq_length + 1),
                generator=generator,
            )
            batches.append(shard_batch(tokens, rank, world).to(device))

        def update(batch):
            return train_step(
                model,
                optimizer,
                batch,
                precision=args.precision,
                micro_batch_size=args.micro_batch_size,
            )

        for batch in batches[: args.warmup_steps]:
            update(batch)
        model.loads.zero_()
        model.timer.enabled = True
        dist.barrier(device_ids=[device.index])
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for batch in batches[args.warmup_steps :]:
            loss, n = update(batch)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated(device)
        stats = torch.tensor(
            [elapsed, peak, model.timer.milliseconds() / args.steps],
            device=device,
            dtype=torch.float64,
        )
        dist.all_reduce(stats, op=dist.ReduceOp.MAX)
        loss, count = global_metrics(loss, n)
        tokens = count * args.steps
        if (
            not torch.isfinite(loss).item()
            or not (model.loads.sum(1) == tokens * args.top_k).all().item()
        ):
            raise RuntimeError("损失非有限值或专家分发数量异常")
        if rank == 0:
            seconds, peak, comm = stats.tolist()
            params, active = model.parameter_counts()
            tps = tokens / seconds
            imbalance = model.loads.max().item() / (tokens * args.top_k / args.experts)
            result = (
                f"ep={world} backend={backend} experts={args.experts} top_k={args.top_k} "
                f"params={params} active_params={active} last_loss={loss.item():.6f} tokens={tokens} "
                f"max_allocated_per_gpu={peak / 1024**3:.3f} GiB tokens/s={tps:.1f} "
                f"max_to_mean_load={imbalance:.3f} all_to_all_ms_per_step={comm:.3f}"
            )
            if args.peak_tflops is not None:
                mfu = 6 * active * tps / (args.peak_tflops * 1e12 * world)
                result += f" MFU={mfu:.2%}"
            print(result)
            print("assignments_per_layer=", model.loads.tolist())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
