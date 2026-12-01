"""--npu-plan-sram (T69): the memory planner on the SRAM buffers of the programs of the reference.

The planner places a buffer where no live buffer is and reuses a dead one's bytes at once, so
what it makes of a program depends on the order of the program. These tests plan the matmul
programs of npu_programs.py in both orders, time the result on the reference, and check that
the order, not the planner, is what separates single from double buffering.
"""

import random
import re
import subprocess
from pathlib import Path

import pytest
from npu_programs import program, to_mlir, to_ops
from npu_reference import WORKED, NpuConfig, layout, run, sram_bytes_used, tiled_matmul

from forge_importer.execute import FORGE_OPT

CFG = NpuConfig()
needs_tool = pytest.mark.skipif(
    not (FORGE_OPT and FORGE_OPT.exists()), reason="forge-opt is not built"
)


def forge_opt(text: str, *flags: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(FORGE_OPT), *flags], input=text, capture_output=True, text=True,
        timeout=60, check=False,
    )  # fmt: skip


def plan(M, N, K, tm, tn, tk, prefetch):
    """Plans the program with --npu-plan-sram, then returns (steps, offsets by buffer id, the
    remark's numbers, cycles of the planned program on the reference)."""
    steps = program(M, N, K, tm, tn, tk, prefetch=prefetch)
    r = forge_opt(to_mlir(steps, M, N, K), "--npu-plan-sram", "--npu-verify-sram")
    assert r.returncode == 0, r.stderr
    offsets = [int(x) for x in re.findall(r"sram\.alloc \{offset = (\d+)", r.stdout)]
    ids = [s[1] for s in steps if s[0] == "alloc"]
    assert len(offsets) == len(ids)
    peak, no_reuse, lower = map(
        int, re.search(r"SRAM plan (\d+) bytes \(no reuse (\d+), lower bound (\d+)", r.stderr).groups()
    )  # fmt: skip
    cycles = run(
        CFG, to_ops(CFG, steps, M, N, K, dict(zip(ids, offsets, strict=True)))
    ).cycles
    return peak, no_reuse, lower, cycles


SHAPES = [
    WORKED,
    (100, 70, 90, 32, 32, 32),  # partial tiles
    (256, 256, 256, 128, 128, 64),
    (512, 512, 512, 512, 512, 32),  # the tile of the roofline table
    (10, 33, 7, 16, 16, 16),
]


@needs_tool
def test_the_worked_example_planned_in_each_order_is_single_and_double_buffering():
    single = plan(*WORKED, prefetch=False)
    double = plan(*WORKED, prefetch=True)
    # addresses of the second step reuse the first's: 3 buffers, and the time of one buffer
    assert single[0] == 49152 and single[3] == 3636
    # all four slices alive together: 5 buffers, and the time of two
    assert double[0] == 81920 and double[3] == 3348
    # the reference's own layouts for one and two buffers
    assert run(CFG, tiled_matmul(CFG, *WORKED, buffers=1)).sram_peak == 49152
    assert run(CFG, tiled_matmul(CFG, *WORKED, buffers=2)).sram_peak == 81920


@needs_tool
@pytest.mark.parametrize("shape", SHAPES)
def test_planned_in_program_order_is_the_single_buffered_time_and_prefetched_is_no_slower(
    shape,
):
    peak_plain, _, _, cycles_plain = plan(*shape, prefetch=False)
    peak_pf, _, _, cycles_pf = plan(*shape, prefetch=True)
    ref1 = run(CFG, tiled_matmul(CFG, *shape, buffers=1)).cycles
    ref2 = run(CFG, tiled_matmul(CFG, *shape, buffers=2)).cycles
    assert cycles_plain == ref1  # the planner reuses addresses: one buffer
    assert cycles_pf <= ref2 <= ref1  # loading ahead is what double buffering needs
    assert cycles_pf < cycles_plain
    assert peak_pf >= peak_plain  # and it costs SRAM


@needs_tool
@pytest.mark.parametrize("shape", [SHAPES[3]])
def test_the_roofline_row_is_reached_by_planning_alone(shape):
    # 512 x 512 x 32: one buffer 233,188 and two 168,748 cycles, the table of the note
    assert plan(*shape, prefetch=False)[3] == 233188
    assert plan(*shape, prefetch=True)[3] == 168748
    # one buffer needs the reference's single-buffered footprint exactly
    assert plan(*shape, prefetch=False)[0] == sram_bytes_used(
        CFG, *shape[3:], buffers=1
    )


@needs_tool
def test_random_programs_plan_between_the_lower_bound_and_no_reuse_and_fit():
    rng = random.Random(5)
    done = 0
    while done < 12:
        shape = (rng.randint(1, 300), rng.randint(1, 300), rng.randint(1, 300),
                 rng.choice([16, 32, 64, 128]), rng.choice([16, 32, 64, 128]),
                 rng.choice([16, 32, 64]))  # fmt: skip
        if sram_bytes_used(CFG, *shape[3:], buffers=2) > CFG.sram_bytes:
            continue
        for prefetch in (False, True):
            peak, no_reuse, lower, cycles = plan(*shape, prefetch=prefetch)
            assert lower <= peak <= no_reuse
            assert peak <= CFG.sram_bytes
            assert cycles >= 1
        done += 1


@needs_tool
def test_the_plan_is_deterministic_and_replanning_gives_the_same_plan():
    text = to_mlir(program(*WORKED, prefetch=True), *WORKED[:3])
    first = forge_opt(text, "--npu-plan-sram")
    again = forge_opt(first.stdout, "--npu-plan-sram")
    assert first.stdout == forge_opt(text, "--npu-plan-sram").stdout
    assert [x for x in re.findall(r"offset = (\d+)", first.stdout)] == [
        x for x in re.findall(r"offset = (\d+)", again.stdout)
    ]


@pytest.mark.parametrize("shape", SHAPES[1:3])
def test_program_order_matters_beyond_addresses_because_the_queues_are_in_order(shape):
    """Same addresses (the two-slot layout of the reference), two orders. The DMA engine runs its
    ops in order, so with several output tiles the store of one tile holds up the loads of the
    next unless those were issued before it. The planned prefetch program gets the same time."""
    M, N, K, tm, tn, tk = shape
    a_at, b_at, c_at = layout(CFG, tm, tn, tk, 2)
    at = {"a": a_at, "b": b_at, "c": c_at}
    cycles = []
    for prefetch in (False, True):
        steps = program(*shape, prefetch=prefetch, buffers=2)
        offsets = {s[1]: at[s[4]][s[5]] for s in steps if s[0] == "alloc"}
        cycles.append(run(CFG, to_ops(CFG, steps, M, N, K, offsets)).cycles)
    assert cycles[0] == run(CFG, tiled_matmul(CFG, *shape, buffers=2)).cycles
    assert cycles[1] < cycles[0]
    if forge_opt_available():
        assert cycles[1] == plan(*shape, prefetch=True)[3]


def forge_opt_available() -> bool:
    return bool(FORGE_OPT and FORGE_OPT.exists())


def table_rows() -> list[str]:
    """The rows of the table in docs/npu-design.md, "T69: what was built"."""
    rows = []
    for shape in SHAPES:
        plain, pf = plan(*shape, prefetch=False), plan(*shape, prefetch=True)
        ref2 = run(CFG, tiled_matmul(CFG, *shape, buffers=2)).cycles
        m, n, k, tm, tn, tk = shape
        rows.append(
            f"| {m} x {n} x {k}, tile {tm} x {tn} x {tk} | {plain[0]:,} | {plain[3]:,} "
            f"| {pf[0]:,} | {pf[3]:,} | {ref2:,} |"
        )
    return rows


@needs_tool
def test_the_table_of_the_note_is_what_the_planner_gives():
    doc = (Path(__file__).resolve().parents[2] / "docs" / "npu-design.md").read_text()
    for row in table_rows():
        assert row in doc, row


if __name__ == "__main__":
    print("\n".join(table_rows()))
