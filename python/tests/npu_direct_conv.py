"""An estimate of a direct convolution on the simulated NPU (T79), for comparison with the im2col
one the compiler writes.

The compiler runs a convolution as a matmul on an im2col matrix the host builds: the NPU loads
every input value KH x KW times. A direct convolution would load the image once. This builds the
program such a machine would run, in the ops of npu_reference.py, and times it with the same
scoreboard. It is an estimate because it assumes two things the NPU of docs/npu-design.md does not
have, and says so in the table that quotes it:

  - the matrix unit can read a *shifted window* of an SRAM buffer, so the KH x KW taps of the
    kernel all multiply one copy of the input rows (the ISA has only whole packed buffers);
  - activations are laid out with a pixel per row ([H*W, C], what the matmul of the previous layer
    writes), so the rows of the image an output block needs are one contiguous DMA.

For each block of `th` output rows: load the input rows it needs (the padding is not loaded: zeros
are free), multiply, then bias, relu, and the store. The weights and the bias are loaded once. The
next block's rows are loaded before this block's multiply (two slots), as --npu-double-buffer does
for the real program. The multiply is either one instruction that streams all KH x KW taps through
the array (`streamed`, the generous estimate: the same array time as the im2col matmul, which is
one instruction of K = C * KH * KW), or one instruction per tap, each [pixels, C] x [C, O]
accumulating and each paying the drain the model charges every matmul.
"""

from dataclasses import dataclass, replace
from math import ceil

from npu_reference import F32, NpuConfig, eltwise, load, matmul, run, store


@dataclass(frozen=True)
class Conv:
    c: int  # input channels
    h: int
    w: int
    o: int  # output channels
    kernel: tuple[int, int]
    strides: tuple[int, int] = (1, 1)
    padding: tuple[int, int] = (0, 0)
    bias: bool = True
    relu: bool = False

    @property
    def out(self) -> tuple[int, int]:
        (kh, kw), (sh, sw), (ph, pw) = self.kernel, self.strides, self.padding
        return (self.h + 2 * ph - kh) // sh + 1, (self.w + 2 * pw - kw) // sw + 1


def _up(x: int, a: int) -> int:
    return -(-x // a) * a


def input_rows(conv: Conv, r0: int, th: int) -> tuple[int, int]:
    """The rows [lo, hi) of the image that output rows r0 .. r0+th-1 read (padding excluded)."""
    (kh, _), (sh, _), (ph, _) = conv.kernel, conv.strides, conv.padding
    lo = max(0, r0 * sh - ph)
    hi = min(conv.h, (r0 + th - 1) * sh - ph + kh)
    return lo, hi


def block_rows(cfg: NpuConfig, conv: Conv) -> int:
    """The most output rows a block can have so that two slots of input rows and accumulator, the
    weights and the bias fit in the SRAM."""
    oh, ow = conv.out
    (kh, kw) = conv.kernel
    fixed = _up(kh * kw * conv.c * conv.o * F32, cfg.align) + _up(
        conv.o * F32, cfg.align
    )
    for th in range(oh, 0, -1):
        n_in = min(conv.h, (th - 1) * conv.strides[0] + kh)
        slot = _up(n_in * conv.w * conv.c * F32, cfg.align) + _up(
            th * ow * conv.o * F32, cfg.align
        )
        if fixed + 2 * slot <= cfg.sram_bytes:
            return th
    raise ValueError(
        "one output row does not fit the SRAM; this estimate does not tile the channels"
    )


def direct_conv(cfg: NpuConfig, conv: Conv, streamed: bool = True):
    """The ops of the direct convolution, and the report of the scoreboard on them."""
    oh, ow = conv.out
    kh, kw = conv.kernel
    th = block_rows(cfg, conv)
    k = conv.c * kh * kw
    # DDR: the image [H*W, C], the weights [K, O], the bias [1, O], the result [OH*OW, O]
    img, wts = 0, conv.h * conv.w * conv.c * F32
    bias_ddr = wts + k * conv.o * F32
    out_ddr = bias_ddr + conv.o * F32
    # SRAM: weights, bias, then two slots of (input rows, accumulator)
    w_at = 0
    b_at = _up(k * conv.o * F32, cfg.align)
    n_in_max = min(conv.h, (th - 1) * conv.strides[0] + kh)
    in_size = _up(n_in_max * conv.w * conv.c * F32, cfg.align)
    acc_size = _up(th * ow * conv.o * F32, cfg.align)
    slot_at = [
        _up(b_at + conv.o * F32, cfg.align) + s * (in_size + acc_size) for s in (0, 1)
    ]

    blocks = [(r0, min(th, oh - r0)) for r0 in range(0, oh, th)]

    def fetch(i: int):
        r0, rows = blocks[i]
        lo, hi = input_rows(conv, r0, rows)
        at = slot_at[i % 2]
        return load(cfg, f"rows {lo}..{hi}", img + lo * conv.w * conv.c * F32, at,
                    (hi - lo) * conv.w, conv.c * F32, conv.c * F32)  # fmt: skip

    # in the order the compiler writes the real program: the rows, the weights, then the bias
    # (which the matrix unit does not wait for)
    ops = [fetch(0), load(cfg, "weights", wts, w_at, k, conv.o * F32, conv.o * F32)]
    if conv.bias:
        ops.append(load(cfg, "bias", bias_ddr, b_at, 1, conv.o * F32, conv.o * F32))
    for i, (r0, rows) in enumerate(blocks):
        if i + 1 < len(blocks):
            ops.append(fetch(i + 1))
        in_at = slot_at[i % 2]
        acc_at = in_at + in_size
        pixels = rows * ow
        lo, hi = input_rows(conv, r0, rows)
        window = (("sram", in_at, in_at + (hi - lo) * conv.w * conv.c * F32),)
        if streamed:
            # one instruction for all the taps; it reads the input rows once, not an im2col matrix
            op = matmul(cfg, "conv", in_at, w_at, acc_at, pixels, conv.o, k, False)
            ops.append(
                replace(op, reads=window + (("sram", w_at, w_at + k * conv.o * F32),))
            )
        else:
            for tap in range(kh * kw):
                op = matmul(
                    cfg,
                    f"tap {tap}",
                    in_at,
                    w_at,
                    acc_at,
                    pixels,
                    conv.o,
                    conv.c,
                    tap > 0,
                )
                ops.append(
                    replace(
                        op,
                        reads=window
                        + (("sram", w_at, w_at + k * conv.o * F32),)
                        + op.reads[2:],
                    )
                )
        if conv.bias:
            ops.append(
                eltwise(cfg, "bias", acc_at, pixels * conv.o, (b_at, conv.o * F32))
            )
        if conv.relu:
            ops.append(eltwise(cfg, "relu", acc_at, pixels * conv.o))
        ops.append(store(cfg, "store", out_ddr + r0 * ow * conv.o * F32, acc_at, pixels, conv.o * F32, conv.o * F32))  # fmt: skip
    return ops, run(cfg, ops)


def im2col_bytes(conv: Conv) -> int:
    """The bytes of the im2col matrix the host writes: [OH*OW, C*KH*KW] f32."""
    oh, ow = conv.out
    return oh * ow * conv.c * conv.kernel[0] * conv.kernel[1] * F32


def burst_rows(cfg: NpuConfig, row_bytes: int) -> int:
    return ceil(row_bytes / cfg.burst_bytes)
