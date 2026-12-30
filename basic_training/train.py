"""用一批等长、无填充的 token 做一次单卡 FP32 训练更新。"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .model import Transformer


def train_step(
    model: nn.Module, optimizer: torch.optim.Optimizer, tokens: Tensor
) -> tuple[Tensor, int]:
    """输入 [batch, sequence + 1]，返回更新前的平均损失和预测 token 数。"""
    if tokens.ndim != 2 or tokens.size(0) == 0 or tokens.size(1) < 2:
        raise ValueError("至少需要一条样本，每条样本至少有两个 token")
    if tokens.dtype != torch.long:
        raise TypeError("token ID 必须是 torch.long")

    # 例如 [12, 35, 8, 91] 用 [12, 35, 8] 预测 [35, 8, 91]。
    inputs = tokens[:, :-1]
    labels = tokens[:, 1:]
    token_count = labels.numel()

    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)  # [batch, sequence, vocab]
    loss = F.cross_entropy(logits.flatten(0, 1), labels.reshape(-1))
    loss.backward()
    optimizer.step()

    # 让调用者决定何时读取标量，避免每步都同步 GPU。
    return loss.detach(), token_count


def main():
    if not torch.cuda.is_available():
        raise SystemExit("单卡训练入口需要 CUDA 版 PyTorch 和一张可用 GPU。")

    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    model = Transformer().to(device="cuda", dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    # A 组的合成输入，仅用于检查一次完整更新，不依赖外部数据集。
    tokens = torch.randint(model.vocab_size, (8, model.max_seq_len + 1), device="cuda")
    loss, token_count = train_step(model, optimizer, tokens)
    print(f"loss={loss.item():.6f} tokens={token_count}")


if __name__ == "__main__":
    main()
