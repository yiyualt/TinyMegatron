"""单卡基准使用的自回归 Transformer，所有层均关闭 Dropout。"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class TransformerBlock(nn.Module):
    def __init__(self, width: int, heads: int, hidden: int):
        super().__init__()
        self.heads = heads
        self.head_dim = width // heads
        self.attn_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, hidden), nn.GELU(), nn.Linear(hidden, width)
        )

    def _attention(self, q, k, v):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)

    def forward(self, x: Tensor, *, recompute_attention: bool = False) -> Tensor:
        qkv = self.qkv(self.attn_norm(x))
        # 序列并行时，QKV 投影前已收集完整序列。heads 为本进程的头数。
        batch, length, _ = qkv.shape
        # 每个头独立计算，Q、K、V 的形状均为 [batch, heads, length, head_dim]。
        qkv = qkv.view(batch, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        if recompute_attention:
            # 保存 Q、K、V，反向时只重算注意力核心，跳过两侧的线性投影。
            context = checkpoint(self._attention, q, k, v, use_reentrant=False)
        else:
            context = self._attention(q, k, v)
        context = context.transpose(1, 2).reshape(
            batch, length, self.heads * self.head_dim
        )
        x = x + self.proj(context)
        return x + self.ffn(self.ffn_norm(x))


class Transformer(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 32768,
        max_seq_len: int = 2048,
        layers: int = 8,
        width: int = 512,
        heads: int = 8,
        hidden: int = 2048,
        recompute: str = "none",
    ):
        super().__init__()
        if min(vocab_size, max_seq_len, layers, width, heads, hidden) < 1:
            raise ValueError("模型各维度必须为正数")
        if width % heads:
            raise ValueError("模型宽度必须能被注意力头数整除")
        if recompute not in ("none", "full", "selective"):
            raise ValueError("recompute 必须是 none、full 或 selective")

        self.recompute = recompute
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.position_embedding = nn.Embedding(max_seq_len, width)
        self.blocks = nn.ModuleList(
            self._make_block(width, heads, hidden) for _ in range(layers)
        )
        self.norm = nn.LayerNorm(width)
        self.lm_head = nn.Linear(width, vocab_size, bias=False)

    def _make_block(self, width, heads, hidden):
        return TransformerBlock(width, heads, hidden)

    def _positions(self, inputs: Tensor) -> Tensor:
        length = inputs.size(1)
        if length > self.max_seq_len:
            raise ValueError(f"输入长度 {length} 超过模型上限 {self.max_seq_len}")
        return torch.arange(length, device=inputs.device)

    def forward(self, inputs: Tensor) -> Tensor:
        positions = self._positions(inputs)
        x = self.token_embedding(inputs) + self.position_embedding(positions)
        x = self._forward_blocks(x)
        return self.lm_head(self.norm(x))

    def _forward_blocks(self, x: Tensor, blocks=None) -> Tensor:
        mode = self.recompute if self.training and torch.is_grad_enabled() else "none"
        if blocks is None:
            blocks = self.blocks
        for block in blocks:
            if mode == "full":
                # 保存块输入，反向传播时按需重新计算块内的中间结果。
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x, recompute_attention=mode == "selective")
        return x
