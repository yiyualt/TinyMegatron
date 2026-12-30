"""用 torchrun 启动，每个进程管理一张 GPU。"""

import argparse
import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from basic_training.model import Transformer
from basic_training.train import train_step

from .ddp import TinyDDP


def shard_batch(tokens, rank, world_size):
    """沿样本维等分，确保按进程平均梯度等价于按全局 token 平均。"""
    if not 0 <= rank < world_size:
        raise ValueError("进程编号超出范围")
    if tokens.size(0) == 0 or tokens.size(0) % world_size:
        raise ValueError("全局样本数必须为正数且能被进程数整除")
    return tokens.chunk(world_size)[rank]


def global_metrics(loss, count):
    """跨进程汇总损失总和与预测 token 数。"""
    stats = torch.stack(
        (loss.double() * count, loss.new_tensor(count, dtype=torch.float64))
    )
    dist.all_reduce(stats)
    return stats[0] / stats[1], int(stats[1].item())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("tiny", "torch"), default="tiny")
    parser.add_argument("--global-batch-size", type=int, default=8)
    parser.add_argument("--micro-batch-size", type=int, help="每张卡每次前向的样本数")
    parser.add_argument(
        "--bucket-mb", type=int, default=25, help="每个桶的容量 (MiB)，0 表示逐参数同步"
    )
    parser.add_argument(
        "--no-overlap", action="store_true", help="TinyDDP 在反向结束后同步通信"
    )
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument(
        "--recompute", choices=("none", "full", "selective"), default="none"
    )
    parser.add_argument("--steps", type=int, default=1)
    args = parser.parse_args()
    if args.global_batch_size <= 0 or args.steps <= 0 or args.bucket_mb < 0:
        parser.error("批量、步数必须为正，桶容量必须非负")
    if args.micro_batch_size is not None and args.micro_batch_size <= 0:
        parser.error("每个小批次至少包含一条样本")
    if args.backend == "torch" and (args.no_overlap or not args.bucket_mb):
        parser.error("关闭通信重叠或逐参数同步仅适用于 TinyDDP")
    if "LOCAL_RANK" not in os.environ or not torch.cuda.is_available():
        parser.error("请使用 torchrun 在 CUDA 环境中启动")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error("当前 CUDA 设备不支持 BF16")

    dist.init_process_group("nccl")
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        if args.global_batch_size % world_size:
            parser.error("全局样本数必须能被进程数整除")
        torch.manual_seed(42)
        torch.set_float32_matmul_precision("highest")
        model = Transformer(recompute=args.recompute).to(device)
        if args.backend == "tiny":
            parallel = TinyDDP(
                model,
                bucket_bytes=args.bucket_mb * 1024**2,
                overlap=not args.no_overlap,
            )
        else:
            parallel = DistributedDataParallel(
                model, device_ids=[device.index], bucket_cap_mb=args.bucket_mb
            )
        optimizer = torch.optim.AdamW(parallel.parameters(), lr=3e-4)

        # 各进程构造相同的合成全局批次，只把自己的样本搬到本卡。
        generator = torch.Generator().manual_seed(42)
        for step in range(1, args.steps + 1):
            tokens = torch.randint(
                model.vocab_size,
                (args.global_batch_size, model.max_seq_len + 1),
                generator=generator,
            )
            local = shard_batch(tokens, rank, world_size).to(device)
            loss, count = train_step(
                parallel,
                optimizer,
                local,
                micro_batch_size=args.micro_batch_size,
                precision=args.precision,
            )
            loss, count = global_metrics(loss, count)
            if rank == 0:
                print(
                    f"step={step} backend={args.backend} world_size={world_size} "
                    f"loss={loss.item():.6f} tokens={count}"
                )
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
