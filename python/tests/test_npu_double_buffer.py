"""--npu-double-buffer (T71): the loads of the next step issued before the matmul of this one.

The pass only reorders. So the checks are of three kinds: the numbers do not change (bit for bit,
because the same products are added in the same order); the order is the one double buffering
needs (every step's loads, and the next tile's accumulator, come before the matmul that precedes
them); and the machine is faster by the amounts docs/npu-design.md quotes, which are the cycles
npu_reference.py gives the planned program.
"""

import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
from npu_interp import execute, parse
from npu_programs import program, to_mlir, to_ops
from npu_reference import WORKED, NpuConfig, run, tiled_matmul
from test_npu_lowering import MODELS, SMALL_TILES, lowered, mlp_text, random_layers

from forge_importer.execute import FORGE_OPT

CFG = NpuConfig()
pytestmark = pytest.mark.skipif(
    not (FORGE_OPT and FORGE_OPT.exists()), reason="forge-opt is not built"
)

DOUBLE = "--npu-double-buffer"
PLAN = ["--npu-plan-sram", "--npu-verify-sram"]


def forge_opt(text: str, *flags: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(FORGE_OPT), *flags], input=text, capture_output=True, text=True,
        timeout=120, check=False,
    )  # fmt: skip


def run_ok(text: str, *flags: str) -> subprocess.CompletedProcess:
    r = forge_opt(text, *flags)
    assert r.returncode == 0, r.stderr
    return r


def operands(shape):
    M, N, K = shape[:3]
    rng = np.random.default_rng(sum(shape))
    return (
        rng.normal(0, 1, (M, K)).astype(np.float32),
        rng.normal(0, 1, (K, N)).astype(np.float32),
    )


def plan_and_run(shape, flags):
    """The plain-order program of `shape`, through `flags`: (SRAM bytes, cycles, product)."""
    text = to_mlir(program(*shape, prefetch=False), *shape[:3])
    r = run_ok(text, *flags)
    a, b = operands(shape)
    (c,), report = execute(parse(r.stdout), [a, b])
    np.testing.assert_allclose(c, a @ b, rtol=1e-3, atol=1e-3)
    peak = int(re.search(r"SRAM plan (\d+) bytes", r.stderr).group(1))
    return peak, report.cycles, c


SHAPES = [
    WORKED,
    (100, 70, 90, 32, 32, 32),  # partial tiles
    (256, 256, 256, 128, 128, 64),
    (512, 512, 512, 512, 512, 32),  # the tile of the roofline table
    (10, 33, 7, 16, 16, 16),
]
# (SRAM bytes, cycles) of the planned program, with the pass and without
WITH_PASS = {
    SHAPES[0]: (81920, 3348),
    SHAPES[1]: (27136, 16658),
    SHAPES[2]: (262144, 45616),
    SHAPES[3]: (1310720, 168748),
    SHAPES[4]: (2816, 1062),
}
PLAIN = {
    SHAPES[0]: (49152, 3636),
    SHAPES[1]: (12288, 18832),
    SHAPES[2]: (131072, 61456),
    SHAPES[3]: (1179648, 233188),
    SHAPES[4]: (1408, 1179),
}


# ---------------------------------------------------------------- the machine gets faster


@pytest.mark.parametrize("shape", SHAPES)
def test_the_pass_takes_the_single_buffered_program_to_the_double_buffered_time(shape):
    plain = plan_and_run(shape, PLAN)
    done = plan_and_run(shape, [DOUBLE, *PLAN])
    assert plain[:2] == PLAIN[shape]
    assert done[:2] == WITH_PASS[shape]
    # the same products added in the same order: not close, equal
    assert np.array_equal(plain[2], done[2])


def test_the_worked_example_and_the_roofline_row_of_the_note():
    assert (PLAIN[WORKED][1], WITH_PASS[WORKED][1]) == (3636, 3348)
    assert run(CFG, tiled_matmul(CFG, *WORKED, buffers=2)).cycles == 3348
    row = SHAPES[3]
    assert (PLAIN[row][1], WITH_PASS[row][1]) == (233188, 168748)
    assert run(CFG, tiled_matmul(CFG, *row, buffers=2)).cycles == 168748


@pytest.mark.parametrize("shape", SHAPES)
def test_it_is_at_least_as_fast_as_the_loads_ahead_program_written_by_hand(shape):
    """T69 wrote that order by hand (prefetch=True) and planned it. The pass does what that
    program does, and also moves the next tile's accumulator, so it is never slower."""
    steps = program(*shape, prefetch=True)
    r = run_ok(to_mlir(steps, *shape[:3]), *PLAN)
    offsets = [int(x) for x in re.findall(r"sram\.alloc \{offset = (\d+)", r.stdout)]
    ids = [s[1] for s in steps if s[0] == "alloc"]
    by_hand = run(
        CFG, to_ops(CFG, steps, *shape[:3], dict(zip(ids, offsets, strict=True)))
    ).cycles
    assert WITH_PASS[shape][1] <= by_hand < PLAIN[shape][1]


# ---------------------------------------------------------------- the order it makes


def kinds(text: str) -> list[str]:
    return [
        op[0] for op in parse(text).ops if op[0] not in ("const", "global", "dalloc")
    ]


def after_pass(shape) -> list[tuple]:
    text = to_mlir(program(*shape, prefetch=False), *shape[:3])
    return [
        op
        for op in parse(run_ok(text, DOUBLE).stdout).ops
        if op[0] in ("alloc", "load", "mm", "store", "eltwise")
    ]


@pytest.mark.parametrize("shape", SHAPES)
def test_every_step_is_loaded_before_the_matmul_that_precedes_it(shape):
    ops = after_pass(shape)
    mm_at = [i for i, op in enumerate(ops) if op[0] == "mm"]
    # the buffers a matmul reads and writes were allocated and (for the slices) loaded before the
    # matmul before it
    for j in range(1, len(mm_at)):
        _, a, b, c, _ = ops[mm_at[j]]
        before = ops[: mm_at[j - 1]]
        loaded = {op[4] for op in before if op[0] == "load"}
        allocated = {op[1] for op in before if op[0] == "alloc"}
        assert {a, b} <= loaded, (j, a, b)
        assert c in allocated, (j, c)


@pytest.mark.parametrize("shape", SHAPES)
def test_it_only_reorders_and_keeps_the_order_of_the_compute_and_of_the_stores(shape):
    text = to_mlir(program(*shape, prefetch=False), *shape[:3])
    before = kinds(text)
    after = kinds(run_ok(text, DOUBLE).stdout)
    assert sorted(before) == sorted(after)
    assert before != after

    # the matmuls in the same order: the same tile shapes and accumulate flags
    def mms(t):
        prog = parse(t)
        shapes = {op[1]: op[2] for op in prog.ops if op[0] == "alloc"}
        return [
            (shapes[op[1]], shapes[op[2]], op[4]) for op in prog.ops if op[0] == "mm"
        ]

    assert mms(text) == mms(run_ok(text, DOUBLE).stdout)


@pytest.mark.parametrize("shape", SHAPES)
def test_running_it_twice_changes_nothing(shape):
    text = to_mlir(program(*shape, prefetch=False), *shape[:3])
    once = run_ok(text, DOUBLE).stdout
    assert run_ok(once, DOUBLE).stdout == once


def test_a_program_with_a_single_matmul_is_left_as_it_is():
    one = (64, 64, 64, 64, 64, 64)
    text = to_mlir(program(*one, prefetch=False), *one[:3])
    assert kinds(run_ok(text, DOUBLE).stdout) == kinds(text)


# ---------------------------------------------------------------- models


@pytest.mark.parametrize(
    "flags", [None, SMALL_TILES[:3]], ids=["npu-tiles", "small-tiles"]
)
@pytest.mark.parametrize("rows,dims,relus", MODELS)
def test_models_give_the_same_numbers_with_and_without_the_pass(
    rows, dims, relus, flags
):
    """Layers read what the layer before stored: a load that went ahead of such a store would read
    zeros here and the numbers would differ."""
    rng = np.random.default_rng(rows * 7 + sum(dims))
    text = mlp_text(rows, random_layers(rng, dims, relus))
    x = rng.normal(0, 1, (rows, dims[0])).astype(np.float32)
    prepared = lowered(text, *(flags or ["--forge-fuse", "--forge-tile=budget=1048576 acc-budget=1048576 min-tile=32", "--convert-forge-to-npu"]))  # fmt: skip
    plain = lowered(prepared, *PLAN)
    ahead = lowered(prepared, DOUBLE, *PLAN)
    (a,), plain_report = execute(parse(plain), [x])
    (b,), ahead_report = execute(parse(ahead), [x])
    assert np.array_equal(a, b)
    assert ahead_report.cycles <= plain_report.cycles


def test_the_models_are_not_all_single_matmuls():
    """Guard for the test above: some of these models have layers that read each other's output
    and several tiles, so the conflict check has something to do."""
    rng = np.random.default_rng(0)
    text = lowered(
        mlp_text(37, random_layers(rng, [50, 41, 17, 9], [True, True, False])),
        *SMALL_TILES[:3],
    )
    assert text.count("npu.matmul_tile") > 10
    assert text.count("memref.alloc()") == 2


def test_the_pipeline_makes_the_roofline_row_from_a_forge_matmul():
    text = (
        "func.func @main(%x: tensor<512x512xf32>, %y: tensor<512x512xf32>) -> tensor<512x512xf32> {\n"
        "  %0 = forge.matmul %x, %y : (tensor<512x512xf32>, tensor<512x512xf32>) -> tensor<512x512xf32>\n"
        "  return %0 : tensor<512x512xf32>\n}\n"
    )
    r = run_ok(text, "--forge-npu-pipeline")
    rng = np.random.default_rng(0)
    x, y = rng.normal(0, 1, (2, 512, 512)).astype(np.float32)
    (c,), report = execute(parse(r.stdout), [x, y])
    np.testing.assert_allclose(c, x @ y, rtol=1e-3, atol=1e-3)
    assert (report.cycles, report.sram_peak) == (168748, 1_310_720)
    ref = run(CFG, tiled_matmul(CFG, 512, 512, 512, 512, 512, 32, buffers=2))
    assert report.cycles == ref.cycles
    assert report.dma_bytes == ref.dma_bytes


def matmul_text(m, n, k):
    return (
        f"func.func @main(%x: tensor<{m}x{k}xf32>, %y: tensor<{k}x{n}xf32>) -> tensor<{m}x{n}xf32> {{\n"
        f"  %0 = forge.matmul %x, %y : (tensor<{m}x{k}xf32>, tensor<{k}x{n}xf32>) -> tensor<{m}x{n}xf32>\n"
        f"  return %0 : tensor<{m}x{n}xf32>\n}}\n"
    )


@pytest.mark.parametrize(
    "shape",
    [(100, 10, 784), (256, 1000, 512), (1024, 1024, 1024), (777, 1313, 999),
     (1, 4096, 4096), (4096, 4096, 4096)],
)  # fmt: skip
def test_the_double_buffered_program_still_fits_the_sram(shape):
    """It needs more SRAM than the plain order (the next step's slices and the next tile's
    accumulator are alive too). D5 reserved that: staged slices plus two accumulators fit."""
    r = run_ok(matmul_text(*shape), "--forge-npu-pipeline", "-o", "/dev/null")
    peak, no_reuse, lower = map(
        int,
        re.search(
            r"SRAM plan (\d+) bytes \(no reuse (\d+), lower bound (\d+)", r.stderr
        ).groups(),
    )
    assert lower <= peak <= CFG.sram_bytes
    assert peak < no_reuse


def test_random_linear_layers_with_bias_and_relu_fit_the_sram():
    """Sixty shapes (a bias row is alive too), from 1 to 3000 on each axis."""
    import random

    rng = random.Random(11)
    worst = 0
    for _ in range(60):
        m, k, n = (
            rng.choice([rng.randint(1, 64), rng.randint(1, 600), rng.randint(500, 3000)])
            for _ in range(3)
        )  # fmt: skip
        layer = [(np.zeros((n, k), np.float32), np.zeros(n, np.float32), True)]
        r = run_ok(mlp_text(m, layer), "--forge-npu-pipeline", "-o", "/dev/null")
        worst = max(worst, int(re.search(r"SRAM plan (\d+)", r.stderr).group(1)))
    assert worst <= CFG.sram_bytes


# ---------------------------------------------------------------- the tables of the note


def table_rows() -> list[str]:
    rows = []
    for shape in SHAPES:
        plain = plan_and_run(shape, PLAN)
        done = plan_and_run(shape, [DOUBLE, *PLAN])
        ref2 = run(CFG, tiled_matmul(CFG, *shape, buffers=2)).cycles
        m, n, k, tm, tn, tk = shape
        rows.append(
            f"| {m} x {n} x {k}, tile {tm} x {tn} x {tk} | {plain[0]:,} | {plain[1]:,} "
            f"| {done[0]:,} | {done[1]:,} | {ref2:,} |"
        )
    return rows


LARGE = [(100, 10, 784), (256, 1000, 512), (1024, 1024, 1024), (777, 1313, 999)]
ONE_BUFFER = [
    "--forge-fuse",
    "--forge-tile=budget=1048576 acc-budget=1048576 min-tile=32",
    "--convert-forge-to-npu",
    *PLAN,
]


def through_the_compiler(shape, flags):
    """A forge.matmul of M x N x K through `flags`, run on numpy: (cycles, SRAM bytes, MXU use)."""
    m, n, k = shape
    a, b = operands((m, n, k))
    (c,), report = execute(parse(run_ok(matmul_text(m, n, k), *flags).stdout), [a, b])
    np.testing.assert_allclose(c, a @ b, rtol=2e-3, atol=2e-3)
    use = report.macs / (report.cycles * CFG.mxu_rows * CFG.mxu_cols)
    return report.cycles, report.sram_peak, use


def large_rows() -> list[str]:
    rows = []
    for m, n, k in LARGE:
        one = through_the_compiler((m, n, k), ONE_BUFFER)
        two = through_the_compiler((m, n, k), ["--forge-npu-pipeline"])
        rows.append(
            f"| {m} x {n} x {k} | {one[0]:,} | {one[2]:.1%} | {one[1]:,} "
            f"| {two[0]:,} | {two[2]:.1%} | {two[1]:,} |"
        )
    return rows


def test_a_forge_matmul_is_faster_through_the_pipeline_than_with_one_buffer():
    for shape in LARGE:
        one = through_the_compiler(shape, ONE_BUFFER)
        two = through_the_compiler(shape, ["--forge-npu-pipeline"])
        assert two[0] < one[0] and two[2] > one[2]
        assert two[1] >= one[1]  # and it costs SRAM


def test_the_tables_of_the_note_are_what_the_pass_gives():
    doc = (Path(__file__).resolve().parents[2] / "docs" / "npu-design.md").read_text()
    for row in table_rows() + large_rows():
        assert row in doc, row


if __name__ == "__main__":
    print("\n".join(table_rows() + large_rows()))
