"""INT8 quantization of a PyTorch model through the forge dialect (T80).

    scales = calibrate(model, [batch, ...])      # the input scale of each Linear and Conv2d
    quantized = quantize(forge_text, scales)     # the program with those layers in int8

The weights are quantized by the compiler (`--forge-quantize`): per output channel, symmetric, from
the weights themselves. The activations cannot be: each layer's input scale comes from running the
float model on sample inputs (calibration) and taking the largest absolute value it saw, over 127.

`reference_mlp` is the same arithmetic in numpy, operation for operation in float32, so a test can
require the compiled program (on the CPU) to give the same bits. Rounding is half to even and the
range is [-127, 127], as in `forge.quantize`.
"""

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from . import execute

QMAX = 127


def calibrate(model: nn.Module, batches: Sequence[torch.Tensor]) -> list[float]:
    """The activation scale of the input of each Linear and Conv2d, in the order the model calls
    them: the largest |x| over all the batches, divided by 127 (1.0 if the input was all zero)."""
    peaks: dict[nn.Module, float] = {}
    order: list[nn.Module] = []

    def watch(module: nn.Module, args: tuple) -> None:
        if module not in peaks:
            order.append(module)
            peaks[module] = 0.0
        peaks[module] = max(peaks[module], float(args[0].detach().abs().max()))

    handles = [
        m.register_forward_pre_hook(watch)
        for m in model.modules()
        if isinstance(m, nn.Linear | nn.Conv2d)
    ]
    try:
        with torch.no_grad():
            for batch in batches:
                model(batch)
    finally:
        for h in handles:
            h.remove()
    return [
        float(np.float32(peaks[m]) / np.float32(QMAX)) if peaks[m] > 0 else 1.0
        for m in order
    ]


def quantize(text: str, scales: Sequence[float]) -> str:
    """The importer's text with its Linear and Conv2d layers in int8 (forge level: fused, and
    quantized; lower it with `execute.lower`'s passes to run it)."""
    option = ",".join(repr(float(s)) for s in scales)
    return execute.forge_opt(
        text, "--forge-im2col", "--forge-fuse", f"--forge-quantize=act-scales={option}"
    )


def mlp_layers(model: nn.Sequential) -> list[tuple[np.ndarray, np.ndarray, bool]]:
    """(weight [N, K], bias [N], relu) of each Linear of a Sequential of Linear and ReLU layers,
    the form `reference_mlp` takes."""
    layers = []
    modules = list(model)
    for i, m in enumerate(modules):
        if isinstance(m, nn.Linear):
            relu = i + 1 < len(modules) and isinstance(modules[i + 1], nn.ReLU)
            layers.append((m.weight.detach().numpy(), m.bias.detach().numpy(), relu))
    return layers


# ------------------------------------------------------------------------------ numpy reference


def quantize_np(
    x: np.ndarray, scale: np.ndarray | np.floating | float, axis: int | None = None
) -> np.ndarray:
    """round(clamp(x / scale, -127, 127)) to int8, half to even, in float32."""
    s = np.asarray(scale, dtype=np.float32)
    if axis is not None:
        shape = [1] * x.ndim
        shape[axis] = -1
        s = s.reshape(shape)
    v = np.asarray(x, dtype=np.float32) / s
    v = np.minimum(np.maximum(v, np.float32(-QMAX)), np.float32(QMAX))
    return np.rint(v).astype(np.int8)


def dequantize_np(
    q: np.ndarray, scale: np.ndarray | np.floating | float, axis: int | None = None
) -> np.ndarray:
    s = np.asarray(scale, dtype=np.float32)
    if axis is not None:
        shape = [1] * q.ndim
        shape[axis] = -1
        s = s.reshape(shape)
    return q.astype(np.float32) * s


def qmatmul_np(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """int8 x int8 summed exactly in int32."""
    return a.astype(np.int32) @ b.astype(np.int32)


def weight_scales(w: np.ndarray) -> np.ndarray:
    """Per output channel (columns of a [K, N] weight): max |w| / 127, 1.0 for a zero channel."""
    peak = np.abs(w).max(axis=0).astype(np.float32)
    scales = peak / np.float32(QMAX)
    return np.where(peak > 0, scales, np.float32(1.0)).astype(np.float32)


def reference_mlp(
    layers: list[tuple[np.ndarray, np.ndarray, bool]],
    x: np.ndarray,
    act_scales: Sequence[float],
) -> np.ndarray:
    """A stack of (weight [N, K], bias [N], relu) layers in int8, as the compiled program does it."""
    y = np.asarray(x, dtype=np.float32)
    for (w, b, relu), sx in zip(layers, act_scales, strict=True):
        sx32 = np.float32(sx)
        wt = np.asarray(w, dtype=np.float32).T  # [K, N]
        sw = weight_scales(wt)
        acc = qmatmul_np(quantize_np(y, sx32), quantize_np(wt, sw, axis=1))
        y = dequantize_np(acc, sx32 * sw, axis=1) + np.asarray(b, dtype=np.float32)
        if relu:
            y = np.maximum(y, np.float32(0))
    return y
