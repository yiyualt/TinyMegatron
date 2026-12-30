"""用一批等长、无填充的 token 做一次单卡 FP32 训练更新。"""

from __future__ import annotations

import argparse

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
) -> tuple[Tensor, int]:
    """每次调用更新一次参数，返回整批平均损失和预测 token 数。

    tokens 的形状为 [batch, sequence + 1]。micro_batch_size 限制每次
    前向的样本数，默认整批计算，最后一个小批次可以更短。
    """
    if tokens.ndim != 2 or tokens.size(0) == 0 or tokens.size(1) < 2:
        raise ValueError("至少需要一条样本，每条样本至少有两个 token")
    if tokens.dtype != torch.long:
        raise TypeError("token ID 必须是 torch.long")

    if micro_batch_size is None:
        micro_batch_size = tokens.size(0)
    if isinstance(micro_batch_size, bool) or not isinstance(micro_batch_size, int):
        raise TypeError("micro_batch_size 必须是整数")
    if micro_batch_size <= 0:
        raise ValueError("micro_batch_size 必须大于零")

    token_count = tokens.size(0) * (tokens.size(1) - 1)
    total_loss = torch.zeros((), device=tokens.device, dtype=torch.float32)
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for batch in tokens.split(micro_batch_size):
        # 例如 [12, 35, 8, 91] 用 [12, 35, 8] 预测 [35, 8, 91]。
        inputs, labels = batch[:, :-1], batch[:, 1:]
        logits = model(inputs)
        # 按整步的预测位置数归一化，尾批中的每个 token 也有相同权重。
        loss_sum = F.cross_entropy(
            logits.flatten(0, 1), labels.reshape(-1), reduction="sum"
        )
        (loss_sum / token_count).backward()
        total_loss.add_(loss_sum.detach())
        del logits, loss_sum  # 在下一次前向前释放本批输出。

    optimizer.step()
    return total_loss / token_count, token_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--micro-batch-size", type=int, help="每次前向的最大样本数，默认整批"
    )
    args = parser.parse_args()
    if args.micro_batch_size is not None and args.micro_batch_size <= 0:
        parser.error("--micro-batch-size 必须大于零")
    if not torch.cuda.is_available():
        raise SystemExit("单卡训练入口需要 CUDA 版 PyTorch 和一张可用 GPU。")

    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    model = Transformer().to(device="cuda", dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    # 固定整步输入，仅改变每次前向的样本数。
    tokens = torch.randint(model.vocab_size, (8, model.max_seq_len + 1), device="cuda")
    loss, token_count = train_step(
        model, optimizer, tokens, micro_batch_size=args.micro_batch_size
    )
    print(f"loss={loss.item():.6f} tokens={token_count}")


if __name__ == "__main__":
    main()
