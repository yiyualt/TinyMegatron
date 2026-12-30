"""用一批等长、无填充的 token 做一次单卡 FP32 或 BF16 混合精度训练更新。"""

from __future__ import annotations

import argparse
from contextlib import nullcontext

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .model import Transformer


def train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    tokens: Tensor,
    *,
    micro_batch_size: int | None = None,
    labels: Tensor | None = None,
    precision: str = "fp32",
) -> tuple[Tensor, int]:
    """每次调用更新一次参数，返回整批平均损失和预测 token 数。

    tokens 的形状为 [batch, sequence + 1]。micro_batch_size 限制每次
    前向的样本数，默认整批计算，最后一个小批次可以更短。
    显式传入 labels 时，tokens 和 labels 是已经对齐的输入和目标，形状均为 [B, S]。
    使用 TinyDDP 或 PyTorch DDP 时，传入本进程的样本，返回本地损失和计数。
    模型参数保持 FP32。precision="bf16" 只在前向时启用 BF16 自动混合精度。
    """
    if precision not in ("fp32", "bf16"):
        raise ValueError("precision 必须是 fp32 或 bf16")
    if (
        tokens.ndim != 2
        or not tokens.size(0)
        or tokens.size(1) < (2 if labels is None else 1)
    ):
        raise ValueError("每条样本至少需要一个预测位置")
    if tokens.dtype != torch.long:
        raise TypeError("token ID 必须是 torch.long")

    if micro_batch_size is None:
        micro_batch_size = tokens.size(0)
    if isinstance(micro_batch_size, bool) or not isinstance(micro_batch_size, int):
        raise TypeError("micro_batch_size 必须是整数")
    if micro_batch_size <= 0:
        raise ValueError("micro_batch_size 必须大于零")

    if labels is None:
        tokens, labels = tokens[:, :-1], tokens[:, 1:]
    elif (
        labels.shape != tokens.shape
        or labels.dtype != torch.long
        or labels.device != tokens.device
    ):
        raise ValueError("labels 和输入必须同形状、同设备，类型为 torch.long")
    token_count = tokens.numel()
    total_loss = torch.zeros((), device=tokens.device, dtype=torch.float32)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    batches = tokens.split(micro_batch_size)
    no_sync = getattr(model, "no_sync", nullcontext)
    for index, inputs in enumerate(batches):
        # DDP 的延迟同步必须同时包含前向和反向。最后一次反向同步累积梯度。
        last = index == len(batches) - 1
        with nullcontext() if last else no_sync():
            targets = labels.narrow(0, index * micro_batch_size, inputs.size(0))
            with torch.autocast(
                device_type=tokens.device.type,
                dtype=torch.bfloat16,
                enabled=precision == "bf16",
            ):
                logits = model(inputs)

            # 交叉熵和梯度累积保留 FP32，反向传播在 autocast 外执行。
            # 按整步的预测位置数归一化，尾批中的每个 token 也有相同权重。
            loss_sum = F.cross_entropy(
                logits.flatten(0, 1).float(), targets.reshape(-1), reduction="sum"
            )
            (loss_sum / token_count).backward()
            total_loss.add_(loss_sum.detach())
            del logits, loss_sum  # 在下一次前向前释放本批输出。

    # PyTorch DDP 在 backward 内完成同步，TinyDDP 在此等待未完成的桶。
    finish_grad_sync = getattr(model, "finish_grad_sync", None)
    if finish_grad_sync is not None:
        finish_grad_sync()
    optimizer.step()
    return total_loss / token_count, token_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--precision",
        choices=("fp32", "bf16"),
        default="fp32",
        help="默认 fp32，选择 bf16 启用自动混合精度",
    )
    parser.add_argument(
        "--micro-batch-size", type=int, help="每次前向的最大样本数，默认整批"
    )
    parser.add_argument(
        "--recompute",
        choices=("none", "full", "selective"),
        default="none",
        help="默认关闭，full 重算整个 Transformer 块，selective 只重算注意力核心",
    )
    args = parser.parse_args()
    if args.micro_batch_size is not None and args.micro_batch_size <= 0:
        parser.error("--micro-batch-size 必须大于零")
    if not torch.cuda.is_available():
        raise SystemExit("单卡训练入口需要 CUDA 版 PyTorch 和一张可用 GPU。")
    if args.precision == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error("当前 CUDA 设备不支持 BF16，请使用 --precision fp32")

    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    model = Transformer(recompute=args.recompute).to(device="cuda", dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    # 各组使用相同的初始权重和整步输入。
    tokens = torch.randint(model.vocab_size, (8, model.max_seq_len + 1), device="cuda")
    loss, token_count = train_step(
        model,
        optimizer,
        tokens,
        micro_batch_size=args.micro_batch_size,
        precision=args.precision,
    )
    print(
        f"precision={args.precision} recompute={args.recompute} "
        f"loss={loss.item():.6f} tokens={token_count}"
    )


if __name__ == "__main__":
    main()
