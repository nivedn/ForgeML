"""T45: the three kernels that teach Triton: vector add, softmax, matmul.

Each has a launcher that takes and returns torch tensors, and a plain-torch result to check it
against (tests/test_basics.py). They are not tuned; they are the shape of the thing.
"""

import torch
import triton
import triton.language as tl

# ---------------------------------------------------------------- vector add: one block, one slice


@triton.jit
def _add_kernel(x_ptr, y_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n  # the last block may run past the end
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    tl.store(out_ptr + offsets, x + y, mask=mask)


def vector_add(x: torch.Tensor, y: torch.Tensor, block: int = 256) -> torch.Tensor:
    assert x.shape == y.shape and x.is_contiguous() and y.is_contiguous()
    out = torch.empty_like(x)
    n = x.numel()
    _add_kernel[(triton.cdiv(n, block),)](x, y, out, n, BLOCK=block)
    return out


# ---------------------------------------------------------------- softmax: one block, one row


@triton.jit
def _softmax_kernel(x_ptr, out_ptr, n_cols, row_stride, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < n_cols
    x = tl.load(x_ptr + row * row_stride + cols, mask=mask, other=-float("inf"))
    x = x - tl.max(x, axis=0)  # the maximum goes first so exp cannot overflow
    numerator = tl.exp(x)
    tl.store(
        out_ptr + row * row_stride + cols,
        numerator / tl.sum(numerator, axis=0),
        mask=mask,
    )


def softmax(x: torch.Tensor) -> torch.Tensor:
    """Softmax over the last axis of a 2-D tensor, one program per row, the row in one block."""
    assert x.ndim == 2 and x.is_contiguous()
    rows, cols = x.shape
    out = torch.empty_like(x)
    _softmax_kernel[(rows,)](
        x, out, cols, x.stride(0), BLOCK=triton.next_power_of_2(cols)
    )
    return out


# ---------------------------------------------------------------- matmul: one block, one tile of C


@triton.jit
def _matmul_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):  # fmt: skip
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + rows[:, None] * stride_am + ks[None, :] * stride_ak
    b_ptrs = b_ptr + ks[:, None] * stride_bk + cols[None, :] * stride_bn
    acc = tl.zeros(
        (BLOCK_M, BLOCK_N), dtype=tl.float32
    )  # accumulate in f32 whatever the input
    for k in range(tl.cdiv(K, BLOCK_K)):
        left = K - k * BLOCK_K  # how much of K is left: the last step may be partial
        a = tl.load(a_ptrs, mask=(rows[:, None] < M) & (ks[None, :] < left), other=0.0)
        b = tl.load(b_ptrs, mask=(ks[:, None] < left) & (cols[None, :] < N), other=0.0)
        # ieee: Triton's default on Ampere+ is TF32 (10-bit mantissa), too coarse for an fp32 check
        acc = tl.dot(a, b, acc, input_precision="ieee")
        a_ptrs += BLOCK_K * stride_ak
        b_ptrs += BLOCK_K * stride_bk
    c_ptrs = c_ptr + rows[:, None] * stride_cm + cols[None, :] * stride_cn
    tl.store(c_ptrs, acc, mask=(rows[:, None] < M) & (cols[None, :] < N))


def matmul(
    a: torch.Tensor, b: torch.Tensor, block: tuple[int, int, int] = (32, 32, 32)
) -> torch.Tensor:
    assert a.ndim == b.ndim == 2 and a.shape[1] == b.shape[0]
    m, k = a.shape
    n = b.shape[1]
    c = torch.empty((m, n), device=a.device, dtype=torch.float32)
    grid = (triton.cdiv(m, block[0]), triton.cdiv(n, block[1]))
    _matmul_kernel[grid](
        a, b, c, m, n, k,
        a.stride(0), a.stride(1), b.stride(0), b.stride(1), c.stride(0), c.stride(1),
        BLOCK_M=block[0], BLOCK_N=block[1], BLOCK_K=block[2],
    )  # fmt: skip
    return c
