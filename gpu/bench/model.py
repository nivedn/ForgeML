"""The arithmetic of the T49 benchmark, with no torch and no GPU in it: what a linear + relu costs
in FLOPs and bytes, where the roofline of a device is, and the tables the numbers go into.

The byte counts are a model, not a measurement, and the write-up says so. `ideal_bytes` is what a
fused kernel must move (read x, w and the bias once, write y once); `eager_bytes` adds the second
pass eager PyTorch makes for the relu (read y, write y again). Real traffic depends on the cache.
"""

from dataclasses import dataclass


def flops(m: int, n: int, k: int) -> int:
    """x[m,k] @ w[n,k].T: a multiply-add is two FLOPs. The bias add and the relu are not counted."""
    return 2 * m * n * k


def ideal_bytes(m: int, n: int, k: int, element: int, bias: bool = True) -> int:
    """Read x, w and the bias once, write y once."""
    return (m * k + n * k + (n if bias else 0) + m * n) * element


def eager_bytes(m: int, n: int, k: int, element: int, bias: bool = True) -> int:
    """Eager PyTorch: linear writes y (the bias is added inside it), then relu reads y and writes
    y again. Two more passes over the output than the fused kernel."""
    return ideal_bytes(m, n, k, element, bias) + 2 * m * n * element


def intensity(flop: float, nbytes: float) -> float:
    """FLOP per byte."""
    return flop / nbytes


def ridge(peak_flops: float, peak_bandwidth: float) -> float:
    """The intensity where the memory roof meets the compute roof."""
    return peak_flops / peak_bandwidth


def roof(peak_flops: float, peak_bandwidth: float, at: float) -> float:
    """The most a kernel of intensity `at` can attain: min(compute roof, bandwidth x intensity)."""
    return min(peak_flops, peak_bandwidth * at)


def bound(peak_flops: float, peak_bandwidth: float, at: float) -> str:
    return "memory" if at < ridge(peak_flops, peak_bandwidth) else "compute"


@dataclass(frozen=True)
class Point:
    """One kernel on one shape."""

    kernel: str  # "eager" or "fused"
    m: int
    n: int
    k: int
    seconds: float
    nbytes: int  # the byte model for this kernel

    @property
    def flops(self) -> int:
        return flops(self.m, self.n, self.k)

    @property
    def attained(self) -> float:
        """FLOP per second."""
        return self.flops / self.seconds

    @property
    def intensity(self) -> float:
        return intensity(self.flops, self.nbytes)

    @property
    def bandwidth(self) -> float:
        """Bytes per second the byte model implies."""
        return self.nbytes / self.seconds


def efficiency(p: Point, peak_flops: float, peak_bandwidth: float) -> float:
    """Attained over the roof at this intensity: 1.0 would be the roofline."""
    return p.attained / roof(peak_flops, peak_bandwidth, p.intensity)


def speedup(eager: Point, fused: Point) -> float:
    assert (eager.m, eager.n, eager.k) == (fused.m, fused.n, fused.k)
    return eager.seconds / fused.seconds


SHAPES_QUICK = [
    (1, 1024, 1024),
    (16, 1024, 1024),
    (256, 1024, 1024),
    (1024, 1024, 1024),
    (1024, 4096, 1024),
]
# the layers of a 7B-class transformer, at batch sizes from decoding to prefill
SHAPES_LLM = [
    (m, n, k)
    for m in (1, 8, 64, 512, 2048)
    for n, k in ((4096, 4096), (11008, 4096), (4096, 11008))
]


def table(
    rows: list[tuple[Point, Point]], peak_flops: float, peak_bandwidth: float
) -> list[str]:
    """Markdown rows: shape, eager and fused time, speedup, intensity, bound, attained, % of roof."""
    out = []
    for eager, fused in rows:
        roof_at = roof(peak_flops, peak_bandwidth, fused.intensity)
        out.append(
            f"| {fused.m} x {fused.n} x {fused.k} | {eager.seconds * 1e6:,.1f} | {fused.seconds * 1e6:,.1f} "
            f"| {speedup(eager, fused):.2f}x | {fused.intensity:.1f} "
            f"| {bound(peak_flops, peak_bandwidth, fused.intensity)} "
            f"| {fused.attained / 1e9:,.0f} | {fused.attained / roof_at * 100:.0f}% |"
        )
    return out
