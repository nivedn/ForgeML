"""The simulated NPU of docs/npu-design.md (T67), checked on its executable reference.

Nothing here tests a simulator: there is none yet. These tests check that the design is consistent
with itself (the note quotes numbers, the reference computes them) and that the scoreboard rule
of decision D2 has the properties the note claims. T72 is tested against the same reference.
"""

import random
import re
from math import ceil
from pathlib import Path

import pytest
from npu_reference import (
    F32,
    ROOFLINE_SHAPE,
    ROOFLINE_TILES,
    WORKED,
    NpuConfig,
    Op,
    ProgramError,
    bounds,
    check_program,
    ddr_bytes,
    dma_cycles,
    eltwise,
    load,
    matmul,
    mxu_cycles,
    ridge,
    roofline_rows,
    run,
    sram_bytes_used,
    store,
    tiled_matmul,
    vpu_cycles,
    worked_rows,
)

CFG = NpuConfig()
DOC = (Path(__file__).resolve().parents[2] / "docs" / "npu-design.md").read_text()


# ---------------------------------------------------------------- the numbers of the note


def test_the_machine_table_is_the_default_config():
    assert CFG.sram_bytes == 3 * 2**20 == 3_145_728 and "3,145,728 bytes" in DOC
    assert (
        CFG.dma_bytes_per_cycle == 32 and CFG.dma_setup == 100 and CFG.burst_bytes == 64
    )
    assert (CFG.mxu_rows, CFG.mxu_cols, CFG.mxu_drain) == (32, 32, 32)
    assert (CFG.vpu_lanes, CFG.vpu_latency, CFG.align) == (64, 8, 64)
    assert CFG.peak_flops_per_cycle == 2048 and "**2,048 FLOP per cycle**" in DOC
    assert ridge(CFG) == 64 and "**64 FLOP per byte of DDR traffic**" in DOC


def test_the_cost_formulas_on_the_examples_of_the_note():
    # a 64 x 64 f32 tile out of a larger matrix, and the same bytes contiguous
    assert dma_cycles(CFG, 64, 256) == 612 == dma_cycles(CFG, 1, 16384)
    # the same 4,096 values as a column of a transposed matrix: one 4-byte row each
    assert dma_cycles(CFG, 4096, 4) == 8292
    assert round(8292 / 612, 1) == 13.5 and "8,292" in DOC and "13.5x" in DOC
    assert mxu_cycles(CFG, 64, 64, 64) == 288
    assert mxu_cycles(CFG, 16, 16, 16) == 48
    op = matmul(CFG, "x", 0, 4096, 8192, 16, 16, 16, acc=False)
    assert (op.macs, op.padded_macs) == (4096, 16384)  # 25% useful
    assert vpu_cycles(CFG, 64 * 64) == 72
    # whole blocks: 33 rows cost two blocks, 32 cost one
    assert mxu_cycles(CFG, 33, 32, 10) - 32 == 2 * (mxu_cycles(CFG, 32, 32, 10) - 32)
    # a short row pays for a whole burst
    assert (
        dma_cycles(CFG, 1, 1) == dma_cycles(CFG, 1, 64)
        and dma_cycles(CFG, 1, 65) == 100 + 4
    )


@pytest.mark.parametrize("buffers", [1, 2])
def test_the_worked_example_tables_are_in_the_note(buffers):
    rows = worked_rows(CFG, buffers)
    assert len(rows) == 8
    for row in rows:
        assert row in DOC, row
    assert rows[-1] == f"| total | | | {(3636, 3348)[buffers - 1]} |"


def test_the_worked_example_by_hand():
    # every transfer 612, every matmul 288; four loads and a store on one DMA engine
    load_c, mm = 612, 288
    one = 2 * load_c + mm + 2 * load_c + mm + load_c
    two = (
        2 * load_c + 2 * load_c + mm + load_c
    )  # the second matmul starts after the loads
    assert one == 3636 and two == 3348 and one - two == mm
    r1 = run(CFG, tiled_matmul(CFG, *WORKED, buffers=1))
    r2 = run(CFG, tiled_matmul(CFG, *WORKED, buffers=2))
    assert (r1.cycles, r2.cycles) == (3636, 3348)
    # the multipliers are needed for 512 of the 3,348 cycles
    assert r2.macs == 64 * 64 * 128 and round(r2.macs / 1024 / r2.cycles * 100) == 15


def test_the_roofline_table_is_in_the_note():
    rows = roofline_rows(CFG)
    assert len(rows) == len(ROOFLINE_TILES) == 4
    for row in rows:
        assert row in DOC, row


def test_the_claims_made_about_the_roofline_table():
    sims = {}
    for tm, tn, tk in ROOFLINE_TILES:
        one = run(CFG, tiled_matmul(CFG, *ROOFLINE_SHAPE, tm, tn, tk, buffers=1)).cycles
        two = run(CFG, tiled_matmul(CFG, *ROOFLINE_SHAPE, tm, tn, tk, buffers=2)).cycles
        sims[(tm, tn, tk)] = (one, two)
    # "the run takes 5.2x the MXU bound" at 64 x 64 x 64
    assert round(sims[(64, 64, 64)][1] / 131072, 1) == 5.2
    # "saves 16% to 28%"
    saved = [1 - two / one for one, two in sims.values()]
    assert round(min(saved) * 100) == 16 and round(max(saved) * 100) == 28
    # only the last tile is above the ridge
    above = [
        bounds(CFG, *ROOFLINE_SHAPE, t[0], t[1])["intensity"] > ridge(CFG)
        for t in ROOFLINE_TILES
    ]
    assert above == [False, False, False, True]
    # the 512 x 512 x 32 row decomposes exactly: first slices + 16 matmuls + the store
    first = dma_cycles(CFG, 512, 32 * F32) + dma_cycles(CFG, 32, 512 * F32)
    last = dma_cycles(CFG, 512, 512 * F32)
    mms = 16 * mxu_cycles(CFG, 512, 512, 32)
    assert (first, last, mms) == (4296, 32868, 131584)
    assert first + mms + last == sims[(512, 512, 32)][1] == 168748
    for text in ("4,296", "32,868", "131,584", "168,748", "8,224"):
        assert text in DOC


# ---------------------------------------------------------------- the tile limits (D5)


def test_the_tile_table_of_the_note():
    """The quoted tiles satisfy staged + 2 x accumulator <= SRAM, and the byte counts are the
    tile function's formulas. (The C++ tile_test pins the tiles themselves.)"""
    section = DOC.split("| `[M, N, K]` | tile")[1].split("Two things T70")[0]
    rows = re.findall(
        r"\| ([\d, ]+) \| (\d+), (\d+), (\d+) \| ([\d,]+) \| ([\d,]+) \|", section
    )
    assert len(rows) == 6
    for _, m, n, k, staged, acc in rows:
        m, n, k = int(m), int(n), int(k)
        assert int(staged.replace(",", "")) == 2 * F32 * (m * k + k * n)
        assert int(acc.replace(",", "")) == F32 * m * n
        assert (
            int(staged.replace(",", "")) + 2 * int(acc.replace(",", ""))
            <= CFG.sram_bytes
        )
    # the budgets of the note add up to the SRAM exactly
    assert 2**20 + 2 * 2**20 == CFG.sram_bytes


@pytest.mark.parametrize("tile", ROOFLINE_TILES)
def test_a_double_buffered_tile_fits_the_sram(tile):
    assert sram_bytes_used(CFG, *tile, buffers=2) <= CFG.sram_bytes
    run(
        CFG, tiled_matmul(CFG, *ROOFLINE_SHAPE, *tile, buffers=2)
    )  # the verifier accepts it


# ---------------------------------------------------------------- the scoreboard (D2)


def _dma(name, space_in, space_out, cycles=10):
    return Op(
        "dma",
        name,
        cycles,
        reads=(space_in,) if space_in else (),
        writes=(space_out,) if space_out else (),
    )


def test_raw_war_and_waw_wait_and_independent_ops_overlap():
    w = ("sram", 0, 64)
    r_other = ("sram", 64, 128)
    # read after write: the matmul-like reader waits for the DMA that fills its input
    ops = [
        Op("dma", "fill", 10, writes=(w,)),
        Op("vpu", "read", 5, reads=(w,), writes=(r_other,)),
    ]
    assert run(CFG, ops).start == [0, 10]
    # write after read: a DMA that refills a buffer waits for the unit still reading it
    ops = [
        Op("vpu", "read", 30, reads=(w,), writes=(r_other,)),
        Op("dma", "refill", 10, writes=(w,)),
    ]
    assert run(CFG, ops).start == [0, 30]
    # write after write
    ops = [Op("vpu", "w1", 30, writes=(w,)), Op("dma", "w2", 10, writes=(w,))]
    assert run(CFG, ops).start == [0, 30]
    # two readers of the same bytes do not conflict
    ops = [
        Op("vpu", "r1", 30, reads=(w,), writes=(r_other,)),
        Op("mxu", "r2", 10, reads=(w,), writes=(("sram", 128, 192),)),
    ]
    assert run(CFG, ops).start == [0, 0]
    # different bytes, different engines: they overlap
    ops = [Op("dma", "a", 30, writes=(w,)), Op("vpu", "b", 10, writes=(r_other,))]
    r = run(CFG, ops)
    assert r.start == [0, 0] and r.cycles == 30
    # DDR is a space of its own: a store then a load of the same DDR bytes is a hazard
    d = ("ddr", 0, 64)
    ops = [
        Op("dma", "st", 10, reads=(w,), writes=(d,)),
        Op("dma", "ld", 10, reads=(d,), writes=(r_other,)),
    ]
    assert run(CFG, ops).start == [0, 10]
    # the same offsets in the other space are not the same bytes
    ops = [
        Op("dma", "a", 30, writes=(("ddr", 0, 64),)),
        Op("vpu", "b", 10, writes=(("sram", 0, 64),)),
    ]
    assert run(CFG, ops).start == [0, 0]


def test_one_engine_runs_its_ops_in_order_even_without_a_conflict():
    a, b = ("sram", 0, 64), ("sram", 64, 128)
    r = run(CFG, [Op("dma", "x", 30, writes=(a,)), Op("dma", "y", 10, writes=(b,))])
    assert r.start == [0, 30] and r.cycles == 40


def test_accumulating_matmul_reads_its_own_output():
    first = matmul(CFG, "m0", 0, 4096, 8192, 16, 16, 16, acc=False)
    second = matmul(CFG, "m1", 0, 4096, 8192, 16, 16, 16, acc=True)
    assert ("sram", 8192, 8192 + 1024) in second.reads and (
        "sram",
        8192,
        8192 + 1024,
    ) not in first.reads
    r = run(CFG, [first, second])
    assert r.start == [0, 48]  # same engine, and it also conflicts


# ---------------------------------------------------------------- the verifier (I6)


def test_the_verifier_rejects_what_the_note_says_and_names_the_op():
    ok = load(CFG, "ok", 0, 0, 1, 64, 64)
    assert check_program(CFG, [ok]) == 64
    with pytest.raises(ProgramError, match=r"op 1 \(past the end\).*3145728"):
        check_program(
            CFG, [ok, load(CFG, "past the end", 0, CFG.sram_bytes - 64, 2, 64, 64)]
        )
    with pytest.raises(ProgramError, match=r"op 0 \(misaligned\).*not 64-aligned"):
        check_program(CFG, [load(CFG, "misaligned", 0, 32, 1, 64, 64)])
    # the last byte of the SRAM is fine
    check_program(CFG, [load(CFG, "last", 0, CFG.sram_bytes - 64, 1, 64, 64)])


# ---------------------------------------------------------------- invariants on random programs


def _random_program(rng: random.Random) -> list[Op]:
    ops = []
    for i in range(rng.randint(1, 25)):
        lo = rng.randrange(0, 20) * 64
        hi = lo + rng.randint(1, 6) * 64
        lo2 = rng.randrange(0, 20) * 64
        hi2 = lo2 + rng.randint(1, 6) * 64
        engine = rng.choice(["dma", "mxu", "vpu"])
        ops.append(
            Op(
                engine, f"op{i}", rng.randint(1, 50),
                reads=tuple(rng.sample([("sram", lo, hi), ("ddr", lo, hi)], rng.randint(0, 2))),
                writes=tuple(rng.sample([("sram", lo2, hi2), ("ddr", lo2, hi2)], rng.randint(0, 1))),
            )
        )  # fmt: skip
    return ops


def test_random_programs_keep_hazards_engines_bounds_and_determinism():
    from npu_reference import _conflict

    rng = random.Random(7)
    for _ in range(400):
        ops = _random_program(rng)
        r = run(CFG, ops)
        assert run(CFG, ops).per_op == r.per_op  # I7
        for i in range(len(ops)):
            assert r.end[i] - r.start[i] == ops[i].cycles
            for j in range(i):
                if _conflict(ops[j], ops[i]):
                    assert r.start[i] >= r.end[j], (i, j)  # I1
                if ops[j].engine == ops[i].engine:
                    assert r.start[i] >= r.end[j]  # I2
        assert max(r.busy.values()) <= r.cycles <= sum(o.cycles for o in ops)  # I3


def test_random_matmul_programs_obey_the_roofline_and_the_byte_formula():
    rng = random.Random(11)
    seen_gain = 0
    for _ in range(60):
        M, N, K = (rng.randint(1, 300) for _ in range(3))
        tm, tn, tk = (rng.choice([16, 32, 64, 128]) for _ in range(3))
        if sram_bytes_used(CFG, tm, tn, tk, 2) > CFG.sram_bytes:
            continue
        one = run(CFG, tiled_matmul(CFG, M, N, K, tm, tn, tk, buffers=1))
        two = run(CFG, tiled_matmul(CFG, M, N, K, tm, tn, tk, buffers=2))
        b = bounds(CFG, M, N, K, tm, tn)
        for r in (one, two):
            assert r.dma_bytes == ddr_bytes(M, N, K, tm, tn)  # I5
            assert r.macs == M * N * K
            assert r.cycles >= b["compute_cycles"] and r.cycles >= b["dma_cycles"]  # I4
            assert r.dma_burst_bytes >= r.dma_bytes and r.padded_macs >= r.macs
        assert two.cycles <= one.cycles  # I8
        seen_gain += two.cycles < one.cycles
    assert seen_gain > 10  # the property is not satisfied by never overlapping anything


def test_the_gather_of_a_transposed_weight_is_what_the_note_says():
    """A [K, N] tile read out of a [N, K]-layout weight is one element per row."""
    tile = 64 * 64
    contiguous = dma_cycles(CFG, 64, 64 * F32)
    gathered = dma_cycles(CFG, tile, F32)
    assert gathered > 13 * contiguous


# ---------------------------------------------------------------- the note itself


def test_the_note_covers_what_a_design_note_must():
    for heading in (
        "## The machine",
        "## Time and hazards",
        "## What v1 rules out",
        "## Open questions",
    ):
        assert heading in DOC
    for task in ("T68", "T69", "T70", "T71", "T72", "T73", "T79"):
        assert task in DOC
    assert "The machine is invented" in DOC
    # eltwise on a 64 x 64 tile, the VPU example
    assert eltwise(CFG, "relu", 0, 4096).cycles == 72 and "`8 + 4096 / 64 = 72`" in DOC


def test_every_link_in_the_note_resolves():
    root = Path(__file__).resolve().parents[2] / "docs"
    for target in re.findall(r"\]\(([^)#]+)\)", DOC):
        if target.startswith("http"):
            continue
        assert (root / target).resolve().exists(), target


def test_store_and_load_account_for_burst_bytes():
    op = load(CFG, "l", 0, 0, 3, 100, 128)
    assert (op.dma_bytes, op.dma_burst_bytes) == (300, 3 * 128)
    op = store(CFG, "s", 0, 0, 1, 65, 65)
    assert (op.dma_bytes, op.dma_burst_bytes) == (65, 128)
    assert ceil(65 / 64) == 2


def test_a_strided_transfer_conflicts_over_the_whole_span_it_touches():
    # rows 128 bytes apart: the load reads DDR [0, 64) and [128, 192); a store into the second
    # row must finish before it
    s = store(CFG, "s", 128, 0, 1, 64, 64)
    ld = load(CFG, "l", 0, 4096, 2, 64, 128)
    assert ld.reads == (("ddr", 0, 192),)
    assert run(CFG, [s, ld]).start == [0, s.cycles]


def test_the_sram_high_water_mark_is_rounded_up_to_the_alignment():
    assert check_program(CFG, [load(CFG, "l", 0, 0, 1, 65, 65)]) == 128


def test_busy_cycles_add_up_per_engine():
    r = run(CFG, tiled_matmul(CFG, *WORKED, buffers=2))
    assert r.busy == {"dma": 5 * 612, "mxu": 2 * 288, "vpu": 0, "host": 0}


def test_the_t68_section_names_what_exists():
    root = Path(__file__).resolve().parents[2]
    section = DOC.split("## T68: what was built")[1]
    for op in ("sram.alloc", "dma.load", "dma.store", "matmul_tile", "eltwise"):
        assert f"npu.{op}" in section
        assert (
            f"npu.{op}" in (root / "test" / "Npu" / "errors.mlir").read_text()
            or op == "dma.store"
        )
    for path in ("include/Npu", "lib/Npu", "test/Npu"):
        assert (root / path).is_dir()
    assert "--npu-verify-sram" in section
