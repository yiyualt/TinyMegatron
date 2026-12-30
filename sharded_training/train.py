"""用同一批数据对比 TinyDDP、三种 ZeRO 分片方式和 PyTorch FSDP2。"""

import argparse
import os

import torch
import torch.distributed as dist

from basic_training.model import Transformer
from basic_training.train import train_step
from data_parallel import TinyDDP
from data_parallel.train import global_metrics, shard_batch

from .zero import ShardedAdamW, shard_transformer


def prepare(model, mode, *, prefetch=False, offload=False, **adamw):
    """所有进程调用一次，返回可以直接传给 train_step 的模型和优化器。"""
    if mode != "fsdp" and (prefetch or offload):
        raise ValueError("参数预取与 CPU 卸载使用 fsdp 模式")
    if mode == "ddp":
        model = TinyDDP(model)
    else:
        with torch.no_grad():
            for param in model.parameters():
                dist.broadcast(param, src=0)
        if mode in ("zero1", "zero2"):
            return model, ShardedAdamW(model, stage=int(mode[-1]), **adamw)
        if mode == "zero3":
            model = shard_transformer(model)
        elif mode == "fsdp":
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.fsdp import CPUOffloadPolicy, fully_shard

            device_type = next(model.parameters()).device.type
            mesh = init_device_mesh(device_type, (dist.get_world_size(),))
            options = {"mesh": mesh}
            if offload:
                options["offload_policy"] = CPUOffloadPolicy()
            for block in model.blocks:
                fully_shard(block, reshard_after_forward=True, **options)
            fully_shard(model, reshard_after_forward=True, **options)
            if prefetch:
                for current, following in zip(model.blocks, model.blocks[1:]):
                    current.set_modules_to_forward_prefetch([following])
                    following.set_modules_to_backward_prefetch([current])
        else:
            raise ValueError(f"未知的分片方式 {mode}")
    return model, torch.optim.AdamW(model.parameters(), **adamw)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("ddp", "zero1", "zero2", "zero3", "fsdp"), required=True
    )
    parser.add_argument("--prefetch", action="store_true", help="FSDP2 显式预取相邻块")
    parser.add_argument("--offload", action="store_true", help="FSDP2 将分片卸载到 CPU")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--global-batch-size", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    args = parser.parse_args()
    if args.mode != "fsdp" and (args.prefetch or args.offload):
        parser.error("--prefetch 和 --offload 仅用于 fsdp 模式")
    if min(args.steps, args.global_batch_size, args.micro_batch_size) <= 0:
        parser.error("批量和步数必须为正")
    if "LOCAL_RANK" not in os.environ or not torch.cuda.is_available():
        parser.error("请使用 torchrun 在 CUDA 环境中启动")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error("当前 CUDA 设备不支持 BF16")
    dist.init_process_group("nccl")
    try:
        world = dist.get_world_size()
        rank = dist.get_rank()
        if args.global_batch_size % world:
            parser.error("全局批量必须能被进程数整除")
        torch.manual_seed(42)
        torch.set_float32_matmul_precision("highest")
        base = Transformer(width=2048, heads=32, hidden=8192, layers=8).to(device)
        model, optimizer = prepare(
            base, args.mode, prefetch=args.prefetch, offload=args.offload, lr=3e-4
        )
        generator = torch.Generator().manual_seed(42)
        for step in range(1, args.steps + 1):
            tokens = torch.randint(
                base.vocab_size,
                (args.global_batch_size, base.max_seq_len + 1),
                generator=generator,
            )
            local = shard_batch(tokens, rank, world).to(device)
            torch.cuda.reset_peak_memory_stats(device)
            loss, count = train_step(
                model,
                optimizer,
                local,
                micro_batch_size=args.micro_batch_size,
                precision=args.precision,
            )
            peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            loss, count = global_metrics(loss, count)
            if rank == 0:
                print(
                    f"mode={args.mode} step={step} loss={loss.item():.6f} tokens={count} "
                    f"max_allocated_per_gpu={peak.item() / 1024**3:.3f} GiB"
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
