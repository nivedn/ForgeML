"""T46: y = relu(x @ w.T + b) in one Triton kernel, with autotune configs.

`torch.nn.Linear` followed by `relu` is three trips through memory in eager PyTorch: the matmul
writes its result, the bias add reads it and writes it again, the relu does the same. Here the
bias and the relu are applied to the accumulator while it is still in registers, so the output is
written once. That is the whole kernel: the matmul of kernels/basics.py with a different epilogue
and the weight read as [N, K], PyTorch's layout, instead of [K, N].

Not done here (and left for T49 to measure): grouped program ordering for L2 reuse, split-K,
persistent kernels, and anything specific to one GPU.
"""

import torch
import triton
import triton.language as tl


def configs() -> list[triton.Config]:
    """The tile shapes the autotuner tries. Small and square-ish ones suit small layers (a batch
    of one is a matrix-vector product, where most of a big tile is padding); big ones suit large
    layers. `num_warps` and `num_stages` matter on CUDA; a backend that does not use them ignores
    them."""
    shapes = [  # BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages
        (16, 32, 32, 2, 2), (32, 32, 32, 2, 2), (32, 64, 32, 4, 2), (64, 64, 32, 4, 3),
        (64, 128, 32, 4, 3), (128, 64, 32, 4, 3), (128, 128, 32, 8, 3), (128, 128, 64, 8, 3),
    ]  # fmt: skip
    return [
        triton.Config(
            {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s
        )
        for bm, bn, bk, w, s in shapes
    ]


@triton.jit
def _fused_linear_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr, M, N, K,
    stride_xm, stride_xk, stride_wn, stride_wk, stride_ym, stride_yn,
    HAS_BIAS: tl.constexpr, RELU: tl.constexpr, IEEE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):  # fmt: skip
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    ks = tl.arange(0, BLOCK_K)
    x_ptrs = x_ptr + rows[:, None] * stride_xm + ks[None, :] * stride_xk
    # w is [N, K]: element (k, n) of w.T is w[n, k], so the roles of the strides swap
    w_ptrs = w_ptr + ks[:, None] * stride_wk + cols[None, :] * stride_wn

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(tl.cdiv(K, BLOCK_K)):
        left = K - k * BLOCK_K
        x = tl.load(x_ptrs, mask=(rows[:, None] < M) & (ks[None, :] < left), other=0.0)
        w = tl.load(w_ptrs, mask=(ks[:, None] < left) & (cols[None, :] < N), other=0.0)
        if IEEE:
            acc = tl.dot(x, w, acc, input_precision="ieee")
        else:
            acc = tl.dot(x, w, acc)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    # the epilogue, on the accumulator: the bias once per output (after the K loop, not in it)
    if HAS_BIAS:
        bias = tl.load(b_ptr + cols, mask=cols < N, other=0.0)
        acc += bias[None, :].to(tl.float32)
    if RELU:
        acc = tl.maximum(acc, 0.0)
    y_ptrs = y_ptr + rows[:, None] * stride_ym + cols[None, :] * stride_yn
    tl.store(
        y_ptrs,
        acc.to(y_ptr.dtype.element_ty),
        mask=(rows[:, None] < M) & (cols[None, :] < N),
    )


# The same kernel under the autotuner: it times each config the first time it sees a new
# (M, N, K) and remembers the winner. `fused_linear(..., config=...)` skips it.
_autotuned = triton.autotune(configs=configs(), key=["M", "N", "K"])(
    _fused_linear_kernel
)


def fused_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    relu: bool = True,
    config: tuple[int, int, int] | None = None,
) -> torch.Tensor:
    """relu(x @ weight.T + bias) for x of shape [..., K] and weight [N, K] (PyTorch's Linear).

    `config` is a (BLOCK_M, BLOCK_N, BLOCK_K) to use as it is, with no autotuning; without it the
    autotuner picks one. f32 inputs are multiplied exactly (not in TF32) on CUDA; f16 and bf16
    accumulate in f32 and the result has the input's type.
    """
    assert weight.ndim == 2 and x.shape[-1] == weight.shape[1], (x.shape, weight.shape)
    assert x.dtype == weight.dtype and x.device == weight.device
    if bias is not None:
        assert bias.shape == (weight.shape[0],)
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    m, k = x2.shape
    n = weight.shape[0]
    y = torch.empty((m, n), device=x.device, dtype=x.dtype)
    common = {
        "HAS_BIAS": bias is not None,
        "RELU": relu,
        "IEEE": x.dtype == torch.float32,
    }
    args = (
        x2, weight, bias if bias is not None else y, y, m, n, k,
        x2.stride(0), x2.stride(1), weight.stride(0), weight.stride(1), y.stride(0), y.stride(1),
    )  # fmt: skip
    if config is None:
        grid = lambda meta: (
            triton.cdiv(m, meta["BLOCK_M"]),
            triton.cdiv(n, meta["BLOCK_N"]),
        )
        _autotuned[grid](*args, **common)
    else:
        bm, bn, bk = config
        _fused_linear_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
            *args, **common, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk
        )
    return y.reshape(*lead, n)


def reference(x, weight, bias=None, relu=True):
    """What eager PyTorch does: three kernels (and three trips through memory)."""
    y = torch.nn.functional.linear(x, weight, bias)
    return torch.relu(y) if relu else y


class FusedLinear(torch.nn.Module):
    """A drop-in for `Linear` followed by `ReLU` (M8 plugs this into a vLLM model)."""

    def __init__(
        self, weight: torch.Tensor, bias: torch.Tensor | None, relu: bool = True
    ):
        super().__init__()
        self.weight, self.bias, self.relu = weight, bias, relu

    @classmethod
    def from_linear(cls, linear: torch.nn.Linear, relu: bool = True) -> "FusedLinear":
        bias = None if linear.bias is None else linear.bias.detach()
        return cls(linear.weight.detach(), bias, relu)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_linear(x, self.weight, self.bias, self.relu)
