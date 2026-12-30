"""对已经按专家排序、行数不等的输入计算 Y[e] = X[e] @ W[e].T。"""

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:

    @triton.jit
    def _project(
        X,
        W,
        Y,
        offsets,
        N: tl.constexpr,
        K: tl.constexpr,
        sn: tl.constexpr,
        sk: tl.constexpr,
        M_BLOCK: tl.constexpr,
        N_BLOCK: tl.constexpr,
        K_BLOCK: tl.constexpr,
    ):
        expert = tl.program_id(1)
        start = tl.load(offsets + expert)
        end = tl.load(offsets + expert + 1)
        columns = tl.cdiv(N, N_BLOCK)
        row = start + tl.program_id(0) // columns * M_BLOCK
        if row >= end:
            return
        m = row + tl.arange(0, M_BLOCK)
        n = tl.program_id(0) % columns * N_BLOCK + tl.arange(0, N_BLOCK)
        acc = tl.zeros((M_BLOCK, N_BLOCK), dtype=tl.float32)
        for i in range(tl.cdiv(K, K_BLOCK)):
            k = i * K_BLOCK + tl.arange(0, K_BLOCK)
            x = tl.load(
                X + m[:, None] * K + k[None, :],
                (m[:, None] < end) & (k[None, :] < K),
                0.0,
            )
            w = tl.load(
                W + expert * N * K + k[:, None] * sk + n[None, :] * sn,
                (k[:, None] < K) & (n[None, :] < N),
                0.0,
            )
            acc += tl.dot(x, w)
        tl.store(
            Y + m[:, None] * N + n[None, :], acc, (m[:, None] < end) & (n[None, :] < N)
        )

    @triton.jit
    def _weight_grad(
        X,
        DY,
        DW,
        offsets,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK: tl.constexpr,
        REDUCE: tl.constexpr,
    ):
        expert = tl.program_id(1)
        start = tl.load(offsets + expert)
        end = tl.load(offsets + expert + 1)
        columns = tl.cdiv(K, BLOCK)
        n = tl.program_id(0) // columns * BLOCK + tl.arange(0, BLOCK)
        k = tl.program_id(0) % columns * BLOCK + tl.arange(0, BLOCK)
        acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
        # 每个专家独立归约自己的 token。没有 token 的专家写入零梯度。
        for i in range(tl.cdiv(end - start, REDUCE)):
            m = start + i * REDUCE + tl.arange(0, REDUCE)
            dy = tl.load(
                DY + m[None, :] * N + n[:, None],
                (m[None, :] < end) & (n[:, None] < N),
                0.0,
            )
            x = tl.load(
                X + m[:, None] * K + k[None, :],
                (m[:, None] < end) & (k[None, :] < K),
                0.0,
            )
            acc += tl.dot(dy, x)
        tl.store(
            DW + expert * N * K + n[:, None] * K + k[None, :],
            acc,
            (n[:, None] < N) & (k[None, :] < K),
        )


def _matmul(x, w, offsets):
    groups, n, k = w.shape
    y = x.new_empty((x.size(0), n))
    if x.size(0):
        grid = (triton.cdiv(x.size(0), 64) * triton.cdiv(n, 64), groups)
        _project[grid](x, w, y, offsets, n, k, w.stride(1), w.stride(2), 64, 64, 32)
    return y


class _Grouped(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, offsets):
        ctx.save_for_backward(x, w, offsets)
        return _matmul(x, w, offsets)

    @staticmethod
    def backward(ctx, dy):
        x, w, offsets = ctx.saved_tensors
        dy = dy.contiguous()
        dx = _matmul(dy, w.transpose(1, 2), offsets)
        dw = torch.empty_like(w)
        groups, n, k = w.shape
        grid = (triton.cdiv(n, 64) * triton.cdiv(k, 64), groups)
        _weight_grad[grid](x, dy, dw, offsets, n, k, 64, 32)
        return dx, dw, None


def expert_mlp(x, up, down, counts, backend):
    """两个无偏置线性层之间用 GELU，空专家也参与反向。"""
    supported = triton is not None and x.is_cuda and x.dtype == torch.bfloat16
    if backend == "grouped" and not supported:
        raise ValueError("grouped 需要 Triton 和 CUDA BF16")
    if backend == "loop" or not supported:
        outputs = []
        for part, w1, w2 in zip(x.split(counts.tolist()), up, down):
            outputs.append(F.linear(F.gelu(F.linear(part, w1)), w2))
        return torch.cat(outputs)
    offsets = F.pad(counts.cumsum(0, dtype=torch.int32), (1, 0))
    hidden = _Grouped.apply(x.contiguous(), up.to(x.dtype), offsets)
    return _Grouped.apply(F.gelu(hidden), down.to(x.dtype), offsets)
