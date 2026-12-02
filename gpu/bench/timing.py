"""Timing on the GPU, and the ceilings of the device measured rather than read off a datasheet."""

import itertools
import statistics
import time
from collections.abc import Callable

import torch
from kernels import synchronize


def seconds(
    fn: Callable[[], object], warmup: int = 5, reps: int = 15, inner: int = 5
) -> float:
    """Median seconds for one call. Each timed sample is `inner` calls between two syncs, divided
    by `inner`, so the cost of the sync and of one launch does not dominate a small kernel. The
    warm-up also pays for compilation and autotuning, which must not be timed."""
    for _ in range(warmup):
        fn()
    synchronize()
    run = _graphed(fn, inner) or (lambda: [fn() for _ in range(inner)])
    samples = []
    for _ in range(reps):
        start = time.perf_counter()
        run()
        synchronize()
        samples.append((time.perf_counter() - start) / inner)
    return statistics.median(samples)


def cycling(
    fn, x, w, b, floor_bytes: int = 192 * 2**20
) -> tuple[Callable[[], object], int]:
    """`fn(x, w, b, True)` taking the next of several copies of `w` on each call, and how many
    copies there are (pass it as `inner` to `seconds`). Enough copies that none is still in the
    GPU's L2 cache (the 4090's is 72 MB) when it comes round again: otherwise a memory-bound shape
    times the cache, not the memory."""
    copies = max(2, min(64, -(-floor_bytes // w.nbytes)))
    ws = [w, *(w.clone() for _ in range(copies - 1))]
    turns = itertools.cycle(ws)
    return (lambda: fn(x, next(turns), b, True)), copies


def _graphed(fn: Callable[[], object], inner: int) -> Callable[[], None] | None:
    """On CUDA, `inner` calls recorded into one graph and replayed: the GPU time of the kernels,
    without the ~10-60 us of Python launch cost per call that would dominate a small shape (and
    would punish Triton's autotuned launcher more than torch's C++ one). None where there are no
    CUDA graphs (Metal) or the call cannot be captured; the caller then times plain launches."""
    if not torch.cuda.is_available():
        return None
    try:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(inner):
                fn()
        return graph.replay
    except Exception:  # noqa: BLE001  shortcut: any capture failure falls back to eager timing, not logged
        return None


def measure_peaks(device: str, dtype: torch.dtype = torch.float32) -> dict[str, float]:
    """The roofs of this device as this software stack reaches them:

    bandwidth  a copy of 256 MiB (read it, write it): bytes moved / seconds
    flops      a 4096 x 4096 x 4096 matmul by the vendor library (cuBLAS, Metal Performance Shaders)

    Both are what is *achievable*, below the datasheet's peaks, and are the honest ceilings for a
    comparison of kernels written in the same stack."""
    nbytes = 256 * 2**20
    src = torch.empty(nbytes // 4, device=device, dtype=torch.float32)
    dst = torch.empty_like(src)
    copy = seconds(lambda: dst.copy_(src))
    a = torch.randn(4096, 4096, device=device, dtype=dtype)
    matmul = seconds(lambda: a @ a, warmup=3, reps=7, inner=2)
    return {"bandwidth": 2 * nbytes / copy, "flops": 2 * 4096**3 / matmul}
