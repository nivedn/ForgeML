"""The executable reference for the simulated NPU of docs/npu-design.md (T67).

This is the cost model of the design note as code: what each op costs, and how the three engines
overlap. It is short on purpose. T72 (the C++ simulator) is tested against it, cycle for cycle,
and the numbers in the note are printed by it. If the note and this file disagree, a test fails.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil

F32 = 4  # bytes per element; v1 is f32 only (docs/npu-design.md, "What v1 rules out")


@dataclass(frozen=True)
class NpuConfig:
    """Every number of the machine. The values are assumed, not measured on a chip."""

    sram_bytes: int = 3 * 2**20  # the scratchpad, one flat byte-addressed memory
    align: int = (
        64  # every buffer starts on a multiple of this, and is a multiple of it long
    )
    dma_setup: int = 100  # cycles of latency per DMA descriptor
    burst_bytes: int = 64  # DDR is read and written in bursts of this size
    burst_cycles: int = 2  # cycles per burst: 64 B / 2 = 32 bytes per cycle
    mxu_rows: int = 32  # the matmul unit is an mxu_rows x mxu_cols array of MACs
    mxu_cols: int = 32
    mxu_drain: int = 32  # cycles after the last k step until the result is in SRAM
    mxu_int8_k: int = (
        2  # k steps an int8 matmul takes in one cycle (T81): twice the MACs
    )
    vpu_lanes: int = 64
    vpu_latency: int = 8

    @property
    def dma_bytes_per_cycle(self) -> float:
        return self.burst_bytes / self.burst_cycles

    @property
    def peak_flops_per_cycle(self) -> int:
        return 2 * self.mxu_rows * self.mxu_cols  # a multiply-add is two FLOPs


# ------------------------------------------------------------------------------ op costs


def dma_cycles(cfg: NpuConfig, rows: int, row_bytes: int) -> int:
    """A 2-D transfer of `rows` rows of `row_bytes` bytes. A contiguous block is rows = 1."""
    assert rows >= 1 and row_bytes >= 1
    return cfg.dma_setup + rows * ceil(row_bytes / cfg.burst_bytes) * cfg.burst_cycles


def mxu_cycles(cfg: NpuConfig, m: int, n: int, k: int, int8: bool = False) -> int:
    """C[m,n] (+)= A[m,k] B[k,n]: one k step per cycle per 32 x 32 block of C, plus one drain.
    An int8 matmul takes `mxu_int8_k` k steps a cycle."""
    assert m >= 1 and n >= 1 and k >= 1
    blocks = ceil(m / cfg.mxu_rows) * ceil(n / cfg.mxu_cols)
    return blocks * (ceil(k / cfg.mxu_int8_k) if int8 else k) + cfg.mxu_drain


def vpu_cycles(cfg: NpuConfig, elements: int) -> int:
    assert elements >= 1
    return cfg.vpu_latency + ceil(elements / cfg.vpu_lanes)


# ------------------------------------------------------------------------------ programs


@dataclass(frozen=True)
class Op:
    engine: str  # "dma", "mxu" or "vpu"; "host" for the CPU of T79 (takes no time)
    name: str
    cycles: int
    reads: tuple = ()  # ranges (space, lo, hi): bytes [lo, hi) of "sram" or "ddr"
    writes: tuple = ()
    dma_bytes: int = 0  # bytes the transfer is for
    dma_burst_bytes: int = 0  # bytes it occupies on the DDR bus, in whole bursts
    macs: int = 0  # useful multiply-adds
    padded_macs: int = 0  # what the array did, padded to whole 32 x 32 blocks
    host_bytes: int = 0  # bytes a host op wrote to DDR
    int8: bool = False  # an int8 matmul: its macs run at mxu_int8_k times the f32 rate


def _overlap(a: tuple, b: tuple) -> bool:
    return a[0] == b[0] and a[1] < b[2] and b[1] < a[2]


def _conflict(x: Op, y: Op) -> bool:
    """True when x and y touch common bytes and at least one of them writes."""
    xs = [(r, True) for r in x.writes] + [(r, False) for r in x.reads]
    ys = [(r, True) for r in y.writes] + [(r, False) for r in y.reads]
    return any((wx or wy) and _overlap(rx, ry) for rx, wx in xs for ry, wy in ys)


class ProgramError(ValueError):
    pass


def check_program(cfg: NpuConfig, ops: list[Op]) -> int:
    """The verifier of T68: returns the SRAM high-water mark, raises ProgramError otherwise."""
    peak = 0
    for i, op in enumerate(ops):
        for space, lo, hi in op.reads + op.writes:
            if lo >= hi:
                raise ProgramError(f"op {i} ({op.name}): empty range")
            if space == "sram":
                if hi > cfg.sram_bytes:
                    raise ProgramError(
                        f"op {i} ({op.name}): bytes up to {hi} but SRAM is {cfg.sram_bytes}"
                    )
                if lo % cfg.align:
                    raise ProgramError(
                        f"op {i} ({op.name}): offset {lo} is not {cfg.align}-aligned"
                    )
                peak = max(peak, hi)
    return -(-peak // cfg.align) * cfg.align


@dataclass
class Report:
    cycles: int
    start: list[int]
    end: list[int]
    busy: dict[str, int]
    dma_bytes: int
    dma_burst_bytes: int
    macs: int
    padded_macs: int
    sram_peak: int
    per_op: list[dict] = field(default_factory=list)
    host_bytes: int = 0
    int8_macs: int = 0
    int8_k: int = 2

    @property
    def mxu_utilisation(self) -> float:
        """Useful multiply-adds over what the array could have done in the whole run: 1,024 an f32
        cycle, and `int8_k` times that for the int8 matmuls."""
        if not self.cycles:
            return 0.0
        ideal = (self.macs - self.int8_macs) / 1024 + self.int8_macs / (
            1024 * self.int8_k
        )
        return ideal / self.cycles


def run(cfg: NpuConfig, ops: list[Op]) -> Report:
    """Each engine runs its ops in program order. An op starts when its engine is free and every
    earlier op that conflicts with it (read after write, write after read, write after write) has
    finished. So the schedule can change the time a program takes but never its result."""
    sram_peak = check_program(cfg, ops)
    free = {"dma": 0, "mxu": 0, "vpu": 0, "host": 0}
    busy = {"dma": 0, "mxu": 0, "vpu": 0, "host": 0}
    start: list[int] = []
    end: list[int] = []
    for i, op in enumerate(ops):
        t = free[op.engine]
        for j in range(i):
            if end[j] > t and _conflict(ops[j], op):
                t = end[j]
        start.append(t)
        end.append(t + op.cycles)
        free[op.engine] = t + op.cycles
        busy[op.engine] += op.cycles
    return Report(
        cycles=max(end, default=0),
        start=start,
        end=end,
        busy=busy,
        dma_bytes=sum(o.dma_bytes for o in ops),
        dma_burst_bytes=sum(o.dma_burst_bytes for o in ops),
        macs=sum(o.macs for o in ops),
        padded_macs=sum(o.padded_macs for o in ops),
        host_bytes=sum(o.host_bytes for o in ops),
        int8_macs=sum(o.macs for o in ops if o.int8),
        int8_k=cfg.mxu_int8_k,
        sram_peak=sram_peak,
        per_op=[
            {"op": o.name, "engine": o.engine, "start": s, "end": e}
            for o, s, e in zip(ops, start, end)
        ],
    )


# ------------------------------------------------------------------------------ builders


def load(
    cfg: NpuConfig,
    name: str,
    ddr: int,
    sram: int,
    rows: int,
    row_bytes: int,
    stride: int,
) -> Op:
    """DDR -> SRAM. The rows are `stride` bytes apart in DDR and packed in SRAM."""
    ddr_hi = ddr + (rows - 1) * stride + row_bytes
    return Op(
        "dma", name, dma_cycles(cfg, rows, row_bytes),
        reads=(("ddr", ddr, ddr_hi),), writes=(("sram", sram, sram + rows * row_bytes),),
        dma_bytes=rows * row_bytes,
        dma_burst_bytes=rows * ceil(row_bytes / cfg.burst_bytes) * cfg.burst_bytes,
    )  # fmt: skip


def store(
    cfg: NpuConfig,
    name: str,
    ddr: int,
    sram: int,
    rows: int,
    row_bytes: int,
    stride: int,
) -> Op:
    ddr_hi = ddr + (rows - 1) * stride + row_bytes
    return Op(
        "dma", name, dma_cycles(cfg, rows, row_bytes),
        reads=(("sram", sram, sram + rows * row_bytes),), writes=(("ddr", ddr, ddr_hi),),
        dma_bytes=rows * row_bytes,
        dma_burst_bytes=rows * ceil(row_bytes / cfg.burst_bytes) * cfg.burst_bytes,
    )  # fmt: skip


def matmul(
    cfg: NpuConfig, name: str, a: int, b: int, c: int, m: int, n: int, k: int, acc: bool,
    int8: bool = False,
) -> Op:  # fmt: skip
    """a: [m,k], b: [k,n] and c: [m,n] are packed row-major in SRAM at those byte offsets. With
    `int8`, a and b are i8 (a byte an element) and c is an i32 accumulator."""
    ein = 1 if int8 else F32
    padded = (
        ceil(m / cfg.mxu_rows)
        * cfg.mxu_rows
        * ceil(n / cfg.mxu_cols)
        * cfg.mxu_cols
        * k
    )
    return Op(
        "mxu", name, mxu_cycles(cfg, m, n, k, int8),
        reads=(("sram", a, a + m * k * ein), ("sram", b, b + k * n * ein))
        + ((("sram", c, c + m * n * F32),) if acc else ()),
        writes=(("sram", c, c + m * n * F32),),
        macs=m * n * k, padded_macs=padded, int8=int8,
    )  # fmt: skip


def vpu(cfg: NpuConfig, name: str, elements: int, reads: tuple, writes: tuple) -> Op:
    """A vector-unit op over `elements` values that changes the element type, so is not in place:
    the dequantize and quantize of T81."""
    return Op("vpu", name, vpu_cycles(cfg, elements), reads=reads, writes=writes)


def eltwise(
    cfg: NpuConfig, name: str, buf: int, elements: int, operand: tuple | None = None
) -> Op:
    """In place over `elements` f32 values at `buf` (relu), or with a bias vector read from
    `operand` = (offset, bytes) (bias add)."""
    r = (("sram", buf, buf + elements * F32),)
    extra = (("sram", operand[0], operand[0] + operand[1]),) if operand else ()
    return Op("vpu", name, vpu_cycles(cfg, elements), reads=r + extra, writes=r)


def host(name: str, src: tuple, dst: tuple) -> Op:
    """A host op (T79): reads all of the DDR bytes `src` = (lo, hi) and writes all of `dst`."""
    return Op(
        "host", name, 0,
        reads=(("ddr", *src),), writes=(("ddr", *dst),), host_bytes=dst[1] - dst[0],
    )  # fmt: skip


def _up(x: int, a: int) -> int:
    return -(-x // a) * a


def layout(cfg: NpuConfig, tm: int, tn: int, tk: int, buffers: int):
    """Byte offsets in the SRAM of the A, B and C buffers of tiled_matmul, `buffers` of each."""
    a_sz, b_sz, c_sz = (_up(x * F32, cfg.align) for x in (tm * tk, tk * tn, tm * tn))
    a_at = [s * a_sz for s in range(buffers)]
    b_at = [buffers * a_sz + s * b_sz for s in range(buffers)]
    c_at = [buffers * (a_sz + b_sz) + s * c_sz for s in range(buffers)]
    return a_at, b_at, c_at


def tiled_matmul(
    cfg: NpuConfig, M: int, N: int, K: int, tm: int, tn: int, tk: int, buffers: int = 2
) -> list[Op]:
    """C[M,N] = A[M,K] B[K,N] in DDR, output-stationary: for each tm x tn tile of C, walk K in
    steps of tk. `buffers` slots for the A and B slices (1 = no double buffering) and as many for
    C. The tiles of A and B are stored in DDR at 0, then B, then C; all f32 row-major."""
    a_ddr, b_ddr = 0, M * K * F32
    c_ddr = b_ddr + K * N * F32
    a_at, b_at, c_at = layout(cfg, tm, tn, tk, buffers)
    ops: list[Op] = []
    tile_no = 0
    for m0 in range(0, M, tm):
        em = min(tm, M - m0)
        for n0 in range(0, N, tn):
            en = min(tn, N - n0)
            c = c_at[tile_no % buffers]
            for step, k0 in enumerate(range(0, K, tk)):
                ek = min(tk, K - k0)
                s = (tile_no * ceil(K / tk) + step) % buffers
                tag = f"[{m0},{n0},{k0}]"
                ops.append(
                    load(
                        cfg,
                        "load A" + tag,
                        a_ddr + (m0 * K + k0) * F32,
                        a_at[s],
                        em,
                        ek * F32,
                        K * F32,
                    )
                )
                ops.append(
                    load(
                        cfg,
                        "load B" + tag,
                        b_ddr + (k0 * N + n0) * F32,
                        b_at[s],
                        ek,
                        en * F32,
                        N * F32,
                    )
                )
                ops.append(
                    matmul(cfg, "mm" + tag, a_at[s], b_at[s], c, em, en, ek, acc=k0 > 0)
                )
            ops.append(
                store(
                    cfg,
                    f"store C[{m0},{n0}]",
                    c_ddr + (m0 * N + n0) * F32,
                    c,
                    em,
                    en * F32,
                    N * F32,
                )
            )
            tile_no += 1
    return ops  # fmt: skip


def sram_bytes_used(cfg: NpuConfig, tm: int, tn: int, tk: int, buffers: int) -> int:
    a_sz, b_sz, c_sz = (_up(x * F32, cfg.align) for x in (tm * tk, tk * tn, tm * tn))
    return buffers * (a_sz + b_sz + c_sz)


# ------------------------------------------------------------------------------ roofline


def ddr_bytes(M: int, N: int, K: int, tm: int, tn: int) -> int:
    """Bytes crossing the DDR bus for the output-stationary loop: every row panel of A is read
    once per column tile of C, every column panel of B once per row tile, and C is written once."""
    return F32 * (M * K * ceil(N / tn) + K * N * ceil(M / tm) + M * N)


def bounds(cfg: NpuConfig, M: int, N: int, K: int, tm: int, tn: int) -> dict:
    """The two lower bounds on cycles, ignoring latencies, padding and everything else."""
    flops = 2 * M * N * K
    traffic = ddr_bytes(M, N, K, tm, tn)
    return {
        "flops": flops,
        "ddr_bytes": traffic,
        "intensity": flops / traffic,  # FLOP per DDR byte
        "compute_cycles": flops / cfg.peak_flops_per_cycle,
        "dma_cycles": traffic / cfg.dma_bytes_per_cycle,
    }


def ridge(cfg: NpuConfig) -> float:
    """The intensity (FLOP per byte) where the two bounds meet."""
    return cfg.peak_flops_per_cycle / cfg.dma_bytes_per_cycle


# ------------------------------------------------------------------------------ doc tables

WORKED = (
    64,
    64,
    128,
    64,
    64,
    64,
)  # M, N, K and the tile; the worked example of the note
ROOFLINE_SHAPE = (512, 512, 512)
ROOFLINE_TILES = [(64, 64, 64), (128, 128, 128), (256, 256, 256), (512, 512, 32)]


def worked_rows(cfg: NpuConfig, buffers: int) -> list[str]:
    r = run(cfg, tiled_matmul(cfg, *WORKED, buffers=buffers))
    return [
        f"| {p['op']} | {p['engine']} | {p['start']} | {p['end']} |" for p in r.per_op
    ] + [f"| total | | | {r.cycles} |"]


def roofline_rows(cfg: NpuConfig) -> list[str]:
    rows = []
    for tm, tn, tk in ROOFLINE_TILES:
        b = bounds(cfg, *ROOFLINE_SHAPE, tm, tn)
        one = run(cfg, tiled_matmul(cfg, *ROOFLINE_SHAPE, tm, tn, tk, buffers=1))
        two = run(cfg, tiled_matmul(cfg, *ROOFLINE_SHAPE, tm, tn, tk, buffers=2))
        rows.append(
            f"| {tm} x {tn} x {tk} | {sram_bytes_used(cfg, tm, tn, tk, 2) / 2**20:.2f} "
            f"| {b['ddr_bytes'] / 2**20:.2f} | {b['intensity']:.1f} "
            f"| {b['compute_cycles']:.0f} | {b['dma_cycles']:.0f} "
            f"| {one.cycles} | {two.cycles} | {two.mxu_utilisation * 100:.1f}% |"
        )
    return rows


if __name__ == "__main__":
    cfg = NpuConfig()
    print("ridge", ridge(cfg))
    for bufs in (1, 2):
        print("\n".join(worked_rows(cfg, bufs)), "\n")
    print("\n".join(roofline_rows(cfg)))
