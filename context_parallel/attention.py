"""一个 Q 块与一个 KV 块的注意力。LSE 是每行 softmax 分母的对数。"""

import math

import torch


def use_flash(q, k, v):
    if not q.is_cuda or q.dtype != torch.bfloat16 or q.size(-1) % 8:
        return False
    cuda = torch.backends.cuda
    return cuda.can_use_flash_attention(
        cuda.SDPAParams(q, k, v, None, 0.0, True, False)
    )


def _scores(q, k, causal):
    # 限制同时展开的查询行数，长序列不保存完整的注意力矩阵。
    for start in range(0, q.size(-2), 128):
        rows = slice(start, start + 128)
        scores = (q[:, :, rows].float() @ k.float().transpose(-1, -2)) / math.sqrt(
            q.size(-1)
        )
        if causal:
            mask = torch.ones(scores.shape[-2:], dtype=torch.bool, device=q.device)
            scores.masked_fill_(mask.triu_(diagonal=start + 1), -torch.inf)
        yield rows, scores


def forward_block(q, k, v, causal, flash):
    if flash:
        # PyTorch 的底层算子额外返回合并各段所需的 LSE。所有段等长且 dropout=0。
        out, lse, *aux = torch.ops.aten._scaled_dot_product_flash_attention(
            q, k, v, 0.0, causal
        )
        return out.float(), lse, aux[:6]
    out = torch.empty_like(q, dtype=torch.float32)
    lse = torch.empty(q.shape[:-1], device=q.device, dtype=torch.float32)
    for rows, scores in _scores(q, k, causal):
        lse[:, :, rows] = scores.logsumexp(-1)
        out[:, :, rows] = scores.softmax(-1) @ v.float()
    return out, lse, None


def backward_block(q, k, v, dy, out, lse, causal, aux):
    # 使用所有可见段合并后的 out 和 LSE，梯度才能包含跨段 softmax 的影响。
    if aux is not None:
        return torch.ops.aten._scaled_dot_product_flash_attention_backward(
            dy, q, k, v, out, lse.contiguous(), *aux[:4], 0.0, causal, *aux[4:]
        )
    dq, dk, dv = (torch.zeros_like(t, dtype=torch.float32) for t in (q, k, v))
    scale = 1 / math.sqrt(q.size(-1))
    for rows, scores in _scores(q, k, causal):
        prob = (scores - lse[:, :, rows, None]).exp()
        grad = dy[:, :, rows].float()
        delta = (grad * out[:, :, rows].float()).sum(-1, keepdim=True)
        ds = prob * (grad @ v.float().transpose(-1, -2) - delta) * scale
        dq[:, :, rows] = ds @ k.float()
        dk.add_(ds.transpose(-1, -2) @ q[:, :, rows].float())
        dv.add_(prob.transpose(-1, -2) @ grad)
    return dq, dk, dv
