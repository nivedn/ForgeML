"""Tiled matmul programs for the npu dialect, in the two orders T69 distinguishes.

`program` builds an abstract list of steps; `to_mlir` writes it as npu ops (with offsets, or
without, for the planner), and `to_ops` as the ops of npu_reference.py, so one program can be
verified by forge-opt and timed by the reference with the same addresses.

Steps: ("alloc", id, rows, cols, kind, slot), ("load", "a" | "b", i, j, id), ("mm", a, b, c, acc),
("store", c, i, j). `kind` and `slot` say where npu_reference.layout would put the buffer.
"""

from math import ceil
from typing import NamedTuple

from npu_reference import F32, NpuConfig, load, matmul, store


class Item(NamedTuple):
    """One K step of one output tile."""

    m0: int
    n0: int
    k0: int
    em: int
    en: int
    ek: int
    tile: int
    first: bool
    last: bool
    slot: int


def program(M, N, K, tm, tn, tk, prefetch=False, buffers=1) -> list[tuple]:
    """C[M,N] = A[M,K] B[K,N], output-stationary. In the default order each K step allocates and
    loads after the matmul of the step before it; with `prefetch` the loads of the next step come
    before the matmul of this one, so the two steps' slices are alive together."""
    flat: list[Item] = []
    tile_no = 0
    n_k = ceil(K / tk)
    for m0 in range(0, M, tm):
        for n0 in range(0, N, tn):
            for step, k0 in enumerate(range(0, K, tk)):
                flat.append(
                    Item(m0, n0, k0, min(tm, M - m0), min(tn, N - n0), min(tk, K - k0), tile_no,
                         step == 0, step == n_k - 1, (tile_no * n_k + step) % buffers)
                )  # fmt: skip
            tile_no += 1

    steps: list[tuple] = []
    uid = [0]

    def new(kind, rows, cols, slot):
        uid[0] += 1
        steps.append(("alloc", uid[0], rows, cols, kind, slot))
        return uid[0]

    def fetch(it: Item):
        a, b = new("a", it.em, it.ek, it.slot), new("b", it.ek, it.en, it.slot)
        steps.append(("load", "a", it.m0, it.k0, a))
        steps.append(("load", "b", it.k0, it.n0, b))
        return a, b

    def compute(it: Item, a, b, c):
        steps.append(("mm", a, b, c, it.k0 > 0))
        if it.last:
            steps.append(("store", c, it.m0, it.n0))

    c_of: dict[int, int] = {}

    def c_buffer(it: Item):
        if it.first:
            c_of[it.tile] = new("c", it.em, it.en, it.tile % buffers)
        return c_of[it.tile]

    if not prefetch:
        for item in flat:
            c = c_buffer(item)
            a, b = fetch(item)
            compute(item, a, b, c)
    else:
        pending = fetch(flat[0])
        for s, item in enumerate(flat):
            nxt = fetch(flat[s + 1]) if s + 1 < len(flat) else None
            c = c_buffer(item)
            compute(item, *pending, c)
            pending = nxt
    return steps


def to_mlir(steps, M, N, K, offset_of=None) -> str:
    """`offset_of(kind, slot)` gives the offset of a buffer, or None to leave it for the planner."""
    consts: set[int] = {0}
    shape: dict[int, str] = {}
    body = []

    def idx(v):
        consts.add(v)
        return f"%i{v}"

    for s in steps:
        if s[0] == "alloc":
            _, i, r, c, kind, slot = s
            shape[i] = f"memref<{r}x{c}xf32, 1>"
            off = offset_of(kind, slot) if offset_of else None
            attr = f" {{offset = {off} : i64}}" if off is not None else ""
            body.append(f"  %v{i} = npu.sram.alloc{attr} : {shape[i]}")
        elif s[0] == "load":
            _, mat, i, j, dst = s
            src = f"memref<{M}x{K}xf32>" if mat == "a" else f"memref<{K}x{N}xf32>"
            body.append(
                f"  npu.dma.load %{mat}[{idx(i)}, {idx(j)}] to %v{dst} : {src} to {shape[dst]}"
            )
        elif s[0] == "mm":
            _, a, b, c, acc = s
            flag = " {accumulate}" if acc else ""
            body.append(
                f"  npu.matmul_tile %v{a}, %v{b}, %v{c}{flag} : {shape[a]}, {shape[b]}, {shape[c]}"
            )
        else:
            _, c, i, j = s
            body.append(
                f"  npu.dma.store %v{c} to %c[{idx(i)}, {idx(j)}] : {shape[c]} to memref<{M}x{N}xf32>"
            )
    head = [
        f"func.func @f(%a: memref<{M}x{K}xf32>, %b: memref<{K}x{N}xf32>, %c: memref<{M}x{N}xf32>) {{"
    ]
    head += [f"  %i{v} = arith.constant {v} : index" for v in sorted(consts)]
    return "\n".join(head + body + ["  return", "}"]) + "\n"  # fmt: skip


def to_ops(cfg: NpuConfig, steps, M, N, K, offsets: dict[int, int]):
    """The same program as ops of the reference, with the buffer addresses in `offsets` (by id)."""
    dims: dict[int, tuple[int, int]] = {}
    ops = []
    b_ddr, c_ddr = M * K * F32, M * K * F32 + K * N * F32
    for s in steps:
        if s[0] == "alloc":
            dims[s[1]] = (s[2], s[3])
        elif s[0] == "load":
            _, mat, i, j, dst = s
            r, c = dims[dst]
            base, stride = (0, K * F32) if mat == "a" else (b_ddr, N * F32)
            ops.append(
                load(
                    cfg,
                    f"load {mat}",
                    base + i * stride + j * F32,
                    offsets[dst],
                    r,
                    c * F32,
                    stride,
                )
            )
        elif s[0] == "mm":
            _, a, b, c, acc = s
            (m, k), (_, n) = dims[a], dims[b]
            ops.append(
                matmul(cfg, "mm", offsets[a], offsets[b], offsets[c], m, n, k, acc)
            )
        else:
            _, c, i, j = s
            r, cc = dims[c]
            ops.append(
                store(
                    cfg,
                    "store",
                    c_ddr + i * N * F32 + j * F32,
                    offsets[c],
                    r,
                    cc * F32,
                    N * F32,
                )
            )
    return ops  # fmt: skip
