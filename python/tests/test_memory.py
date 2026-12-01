"""Peak memory: the planner's numbers on real models, the plan replayed on real data, and the heap
of the program that runs on the CPU. The tests that run code need the built compiler and LLVM."""

import re
from pathlib import Path

import numpy as np
import pytest
import torch
from forge_eval import evaluate

from forge_importer import bench, execute, import_module, memory

needs_forge_opt = pytest.mark.skipif(
    not (execute.FORGE_OPT and execute.FORGE_OPT.exists()), reason="needs `just build`"
)
needs_tools = pytest.mark.skipif(
    not (execute.AVAILABLE and execute.FORGE_BENCH and execute.FORGE_BENCH.exists()),
    reason="needs `just build` and LLVM",
)


def _import(case):
    model = case.make()
    x = torch.randn(*case.shape, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        want = model(x).numpy()
    return import_module(model, x), x.numpy(), want


def _planned(text: str, fuse: bool) -> str:
    return execute.forge_opt(text, *execute.pipeline_flags(fuse=fuse))


def _arena_size(planned: str) -> int:
    return int(re.search(r"forge\.arena_size = (\d+)", planned).group(1))


@needs_forge_opt
@pytest.mark.parametrize("fuse", [True, False], ids=["fused", "unfused"])
@pytest.mark.parametrize("case", memory.CASES, ids=lambda c: c.name)
def test_a_model_runs_correctly_with_every_intermediate_at_its_planned_offset(
    case, fuse
):
    """The arena is filled with NaNs and every result is written to, and read from, the bytes the
    plan gave it. A wrong plan would make two live values share bytes and corrupt the answer."""
    text, x, want = _import(case)
    planned = _planned(text, fuse)
    arena = bytearray(b"\xff" * _arena_size(planned))  # 0xFFFFFFFF is a float NaN
    (got,) = evaluate(planned, x, arena)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)


@needs_forge_opt
def test_a_plan_that_lets_live_values_share_bytes_is_caught():
    """The check above must be able to fail: put every value at offset 0."""
    case = memory.CASES[0]
    text, x, want = _import(case)
    planned = _planned(text, True)
    arena = bytearray(b"\xff" * _arena_size(planned))
    (good,) = evaluate(planned, x, arena)
    np.testing.assert_allclose(good, want, rtol=1e-4, atol=1e-4)

    squashed = re.sub(r"forge\.offset = \d+", "forge.offset = 0", planned)
    (bad,) = evaluate(squashed, x, bytearray(b"\xff" * _arena_size(planned)))
    assert not np.allclose(bad, want, rtol=1e-4, atol=1e-4, equal_nan=False)


@needs_forge_opt
@pytest.mark.parametrize("case", memory.CASES, ids=lambda c: c.name)
def test_the_arena_is_between_the_lower_bound_and_no_reuse(case):
    text, _, _ = _import(case)
    for fuse in (True, False):
        p = memory.plan(text, fuse=fuse)
        assert 0 < p.lower_bound <= p.arena <= p.no_reuse


@needs_forge_opt
def test_planning_saves_memory_on_a_deep_model():
    text, _, _ = _import(next(c for c in memory.CASES if c.name == "mlp-4"))
    p = memory.plan(text)
    assert p.arena < 0.5 * p.no_reuse  # layers reuse each other's buffers


@needs_forge_opt
@pytest.mark.parametrize("case", memory.CASES, ids=lambda c: c.name)
def test_fusion_never_needs_more_memory_and_usually_less(case):
    text, _, _ = _import(case)
    fused, unfused = memory.plan(text, fuse=True), memory.plan(text, fuse=False)
    assert fused.no_reuse <= unfused.no_reuse and fused.arena <= unfused.arena
    if (
        "batch of 2" not in case.name
    ):  # a batch of two stays a direct convolution: nothing to fuse
        assert fused.no_reuse < unfused.no_reuse


def test_the_planner_remark_is_parsed():
    found = memory.PLAN_REMARK.search(
        "remark: arena 12288 bytes (no reuse 17408, lower bound 12288)"
    )
    assert found and [int(g) for g in found.groups()] == [12288, 17408, 12288]


@needs_tools
@pytest.mark.parametrize("case", memory.CASES, ids=lambda c: c.name)
def test_the_cpu_program_frees_everything_it_allocates(case):
    text, x, _ = _import(case)
    h = bench.heap(text, x, "vectorize", memory.SMALL_TILES)
    assert h["leaked_bytes"] == 0 and h["allocations"] > 0
    assert h["peak_bytes"] <= h["allocated_bytes"]


@needs_tools
def test_a_second_call_does_not_use_more_memory_than_the_first():
    """No leak: the heap one call needs does not grow with the number of calls."""
    text, x, _ = _import(memory.CASES[0])
    first = bench.heap(text, x, "pipeline")
    again = bench.heap(text, x, "pipeline")
    assert first == again


@needs_tools
def test_the_table_lists_every_number_and_the_command_fails_on_a_leak(
    monkeypatch, capsys
):
    assert memory.main(["--case", "mlp-2"]) == 0
    out = capsys.readouterr().out
    assert "mlp-2" in out and "no reuse" in out and "arena" in out and "CPU peak" in out

    real = memory.measure_case

    def leaky(case):
        row = real(case)
        row.leaked = 5
        return row

    monkeypatch.setattr(memory, "measure_case", leaky)
    assert memory.main(["--case", "mlp-2"]) == 1


def test_a_missing_compiler_says_what_to_do(monkeypatch, capsys):
    monkeypatch.setattr(execute, "FORGE_OPT", None)
    assert memory.main([]) == 1
    assert "forge-opt not found" in capsys.readouterr().err


def test_the_table_reports_the_saving_against_the_arena_not_the_lower_bound():
    plan = memory.Plan(
        arena=600, no_reuse=1000, lower_bound=400
    )  # arena and bound differ
    row = memory.Row("m", plan, memory.Plan(700, 1200, 400), 1500, 1700, 0)
    line = memory.format_table([row]).splitlines()[-1]
    assert "-40%" in line  # 1 - 600 / 1000
    assert "-60%" not in line  # 1 - 400 / 1000


@needs_forge_opt
def test_each_program_is_measured_as_the_one_it_is_and_a_leak_in_either_is_reported(
    monkeypatch,
):
    def fake(text, x, level, budget, fuse=True):
        return {
            "allocations": 1,
            "allocated_bytes": 10,
            "peak_bytes": 100 if fuse else 200,
            "leaked_bytes": 0 if fuse else 7,
        }

    monkeypatch.setattr(memory, "heap", fake)
    row = memory.measure_case(memory.CASES[0])
    assert (row.peak_fused, row.peak_unfused, row.leaked) == (100, 200, 7)


@needs_tools
def test_heap_honors_fusion_and_fusion_lowers_the_peak():
    text, x, _ = _import(next(c for c in memory.CASES if c.name == "mlp-4"))
    fused = bench.heap(text, x, "vectorize", memory.SMALL_TILES, fuse=True)
    unfused = bench.heap(text, x, "vectorize", memory.SMALL_TILES, fuse=False)
    assert fused["peak_bytes"] < unfused["peak_bytes"]


@needs_tools
def test_the_peak_is_at_least_the_largest_buffer_and_tracking_stops_after_the_measured_call():
    text, x, _ = _import(memory.CASES[0])
    h = bench.heap(text, x, "pipeline")
    assert h["peak_bytes"] >= 16 * 16 * 4  # the 16 x 16 result
    result = bench.run_bench(
        text, x, "pipeline", ["--memory", "--reps=2", "--min-time=0.01"]
    )
    assert result["tracked_while_timing"] == 0


@needs_forge_opt
def test_a_plan_whose_size_is_smaller_than_its_value_is_rejected_by_the_replay():
    case = memory.CASES[0]
    text, x, _ = _import(case)
    planned = _planned(text, True)
    cut = re.sub(r"forge\.size = \d+", "forge.size = 4", planned, count=1)
    with pytest.raises(AssertionError):
        evaluate(cut, x, bytearray(b"\xff" * _arena_size(planned)))


def test_only_copies_made_from_constants_count_as_weight_copies():
    text = """
  %0 = forge.const dense<1.0> : tensor<4x2xf32>
  %1 = forge.relu %arg0 {forge.size = 64 : i64} : tensor<4x4xf32>
  %2 = forge.transpose %0 {forge.offset = 0 : i64, forge.size = 32 : i64} : (tensor<4x2xf32>) -> tensor<2x4xf32>
  %3 = forge.transpose %1 {forge.offset = 64 : i64, forge.size = 64 : i64} : (tensor<4x4xf32>) -> tensor<4x4xf32>
  %4 = forge.reshape %0 {forge.offset = 0 : i64, forge.size = 32 : i64} : (tensor<4x2xf32>) -> tensor<8x1xf32>
  %5 = forge.transpose %4 {forge.offset = 32 : i64, forge.size = 16 : i64} : (tensor<8x1xf32>) -> tensor<1x8xf32>
"""
    # %2, %4 and %5 are copies of the constant (%5 through a reshape); %3 transposes an activation
    assert memory.weight_copy_bytes(text) == 32 + 32 + 16


@needs_forge_opt
def test_in_a_linear_model_most_planned_bytes_are_transposed_weights():
    """nn.Linear stores [out, in] and the transpose is not folded, so each layer copies its weight
    at run time: in mlp-2 two of the four planned values are those copies."""
    text, _, _ = _import(memory.CASES[0])
    copies = memory.weight_copy_bytes(memory.forge_planned(text))
    assert copies == 32 * 64 * 4 + 64 * 16 * 4  # both transposed weights, in bytes
    assert copies > 0.5 * memory.plan(text).no_reuse


ROOT = Path(__file__).resolve().parents[2]
WRITEUP = ROOT / "docs" / "writeup.md"


@needs_tools
@pytest.mark.skipif(not WRITEUP.exists(), reason="no docs/writeup.md")
def test_the_memory_table_and_ranges_in_the_writeup_are_what_forge_memory_measures():
    """The write-up quotes these numbers; they are deterministic, so they are checked."""
    text = WRITEUP.read_text()
    rows = [memory.measure_case(c) for c in memory.CASES]
    for r in rows:
        line = next(ln for ln in text.splitlines() if ln.startswith(f"| {r.case} |"))
        cells = [c.strip() for c in line.strip("|").split("|")]
        f, u = r.fused, r.unfused
        assert cells == [
            r.case,
            memory.kib(f.no_reuse),
            memory.kib(r.weight_copies),
            memory.kib(f.lower_bound),
            f"**{memory.kib(f.arena)}**",
            f"-{1 - f.arena / f.no_reuse:.0%}",
            f"**{memory.kib(r.peak_fused)}**",
            "",
            memory.kib(u.no_reuse),
            memory.kib(u.arena),
            memory.kib(r.peak_unfused),
        ], r.case
    saved = [1 - r.fused.arena / r.fused.no_reuse for r in rows]
    assert f"{round(min(saved) * 100)} to {max(saved):.0%}" in text.replace("**", "")
    ratios = [r.peak_fused / r.fused.arena for r in rows]
    assert f"{min(ratios):.1f} to {max(ratios):.1f}x" in text
    assert all(
        r.fused.arena == r.fused.lower_bound for r in rows
    )  # "equal to the lower bound"
    assert all(r.leaked == 0 for r in rows)
