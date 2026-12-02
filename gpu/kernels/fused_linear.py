"""T46: y = relu(x @ w.T + b) in one Triton kernel, with autotune configs.

`torch.nn.Linear` followed by `relu` is three trips through memory in eager PyTorch: the matmul
writes its result, the bias add reads it and writes it again, the relu does the same. Here the
bias and the relu are applied to the accumulator while it is still in registers, so the output is
written once. That is the whole kernel: the matmul of kernels/basics.py with a different epilogue
and the weight read as [N, K], PyTorch's layout, instead of [K, N].

Not done here: grouped program ordering for L2 reuse, persistent kernels, and anything specific
to one GPU. Split-K (`fused_linear_splitk`) is written and tested, but on the decode shapes of a
7B-class model it never won against the plain kernel with a long BLOCK_K (see
docs/gpu-benchmark.md), so `fused_linear` does not use it.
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
        # decode (M of 1 to 64) is bound by reading the weight: a long BLOCK_K keeps many bytes
        # in flight per program. These won the sweep of bench/sweep_decode.py on an RTX 4090.
        (16, 32, 128, 4, 3), (16, 64, 128, 8, 2), (16, 32, 256, 4, 2),
        (64, 32, 128, 4, 3), (64, 128, 128, 8, 2),
    ]  # fmt: skip
    return [
        triton.Config(
            {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=s
        )
        for bm, bn, bk, w, s in shapes
    ]


@triton.jit
def _fused_linear_kernel(
    x_ptr, w_ptr, b_ptr, y_ptr, M, N, K, M_BUCKET,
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
# M_BUCKET (M rounded up to a power of two, passed for this and nothing else) is in the key in place
# of M: a server calls with a different M at every step, and a tuning of 13 configs for each would
# stall it. All the M of a bucket share the config tuned for the first of them.
_autotuned = triton.autotune(configs=configs(), key=["M_BUCKET", "N", "K"])(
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
        x2, weight, bias if bias is not None else y, y, m, n, k, triton.next_power_of_2(m),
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


@triton.jit
def _partial_kernel(
    x_ptr, w_ptr, ws_ptr, M, N, K, k_per_split,
    stride_xm, stride_xk, stride_wn, stride_wk,
    IEEE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):  # fmt: skip
    """One program: a BLOCK_M x BLOCK_N tile of x @ w.T over the K range of its split, written
    (in f32, no bias, no relu) to slice `split` of the workspace."""
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    split = tl.program_id(2)
    k_lo = split * k_per_split
    k_hi = tl.minimum(K, k_lo + k_per_split)
    ks = tl.arange(0, BLOCK_K)
    x_ptrs = x_ptr + rows[:, None] * stride_xm + (k_lo + ks)[None, :] * stride_xk
    w_ptrs = w_ptr + (k_lo + ks)[:, None] * stride_wk + cols[None, :] * stride_wn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(k_lo, k_hi, BLOCK_K):
        left = k_hi - k
        x = tl.load(x_ptrs, mask=(rows[:, None] < M) & (ks[None, :] < left), other=0.0)
        w = tl.load(w_ptrs, mask=(ks[:, None] < left) & (cols[None, :] < N), other=0.0)
        if IEEE:
            acc = tl.dot(x, w, acc, input_precision="ieee")
        else:
            acc = tl.dot(x, w, acc)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk
    out = ws_ptr + split * M * N + rows[:, None] * N + cols[None, :]
    tl.store(out, acc, mask=(rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def _reduce_kernel(
    ws_ptr, b_ptr, y_ptr, M, N,
    SPLIT: tl.constexpr, HAS_BIAS: tl.constexpr, RELU: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """y = relu(sum of the SPLIT slices + bias): the epilogue, once every slice is in."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M * N
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in range(SPLIT):
        acc += tl.load(ws_ptr + s * M * N + offs, mask=mask, other=0.0)
    if HAS_BIAS:
        acc += tl.load(b_ptr + offs % N, mask=mask, other=0.0).to(tl.float32)
    if RELU:
        acc = tl.maximum(acc, 0.0)
    tl.store(y_ptr + offs, acc.to(y_ptr.dtype.element_ty), mask=mask)


def fused_linear_splitk(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    relu: bool = True,
    tile: tuple[int, int, int] = (16, 64, 128),
    split: int = 4,
    num_warps: int = 4,
    num_stages: int = 3,
) -> torch.Tensor:
    """`fused_linear` with K cut into `split` slices that run as separate programs, then a second
    small kernel that adds the slices, the bias and the relu. For a skinny x (a decode step) the
    plain kernel has only N / BLOCK_N programs to spread over the GPU's SMs, and each walks all of
    K; this has `split` times as many, at the price of writing and reading a f32 workspace of
    `split` x M x N."""
    assert weight.ndim == 2 and x.shape[-1] == weight.shape[1], (x.shape, weight.shape)
    assert x.dtype == weight.dtype and x.device == weight.device
    lead = x.shape[:-1]
    x2 = x.reshape(-1, x.shape[-1])
    m, k = x2.shape
    n = weight.shape[0]
    bm, bn, bk = tile
    k_per_split = triton.cdiv(triton.cdiv(k, split), bk) * bk  # a multiple of BLOCK_K
    split = triton.cdiv(k, k_per_split)  # no empty slices
    ws = torch.empty((split, m, n), device=x.device, dtype=torch.float32)
    _partial_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn), split)](
        x2, weight, ws, m, n, k, k_per_split,
        x2.stride(0), x2.stride(1), weight.stride(0), weight.stride(1),
        IEEE=x.dtype == torch.float32, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
        num_warps=num_warps, num_stages=num_stages,
    )  # fmt: skip
    y = torch.empty((m, n), device=x.device, dtype=x.dtype)
    block = 1024
    _reduce_kernel[(triton.cdiv(m * n, block),)](
        ws, bias if bias is not None else y, y, m, n,
        SPLIT=split, HAS_BIAS=bias is not None, RELU=relu, BLOCK=block,
    )  # fmt: skip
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
