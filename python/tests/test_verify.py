"""The correctness harness (forge_importer.verify) and its own correctness.

A harness that cannot say "wrong" proves nothing, so most of these tests feed it something wrong.
The runs that execute code need the built compiler and LLVM; they are skipped without them.
"""

import numpy as np
import pytest
import torch

from forge_importer import execute, verify

needs_tools = pytest.mark.skipif(
    not execute.AVAILABLE, reason="needs `just build` and LLVM"
)

TWO_LAYER = next(c for c in verify.CASES if c.name == "two-layer-mlp")


@needs_tools
@pytest.mark.parametrize("case", verify.CASES, ids=lambda c: c.name)
def test_every_case_matches_pytorch_through_both_front_ends(case):
    rows = verify.verify_case(case, quick=True)
    assert {r.frontend for r in rows} == {"torch", "onnx"}
    assert {r.level for r in rows} == {"pipeline", "tile", "vectorize"}
    assert [r for r in rows if not r.ok] == []
    # the answer is close but is not the same arithmetic: an error of exactly 0 everywhere would
    # mean the compiled code was never compared, or was compared with itself
    assert any(r.tolerance_used > 0 for r in rows)


def test_the_inputs_are_different_and_finite():
    inputs = verify.make_inputs((4, 6))
    assert set(inputs) == {"random", "zeros", "large", "negative"}
    assert all(np.isfinite(x).all() and x.shape == (4, 6) for x in inputs.values())
    assert not inputs["zeros"].any() and (inputs["negative"] < 0).all()
    assert np.allclose(inputs["large"], inputs["random"] * 100)


def test_compare_accepts_what_is_within_the_tolerance_and_nothing_else():
    want = [np.array([1.0, 1000.0], dtype=np.float32)]
    limit = verify.ATOL + verify.RTOL * np.abs(want[0])  # 1.1e-4 and 0.1001
    assert verify.compare([want[0] + 0.5 * limit], want) == (
        pytest.approx(0.5, rel=1e-3),
        True,
    )
    used, ok = verify.compare([want[0] + 2 * limit], want)
    assert not ok and used == pytest.approx(2.0, rel=1e-3)
    # the tolerance is relative: the same absolute error passes at 1000 and fails at 1
    assert (
        verify.compare([want[0] + np.array([0.05, 0.05], dtype=np.float32)], want)[1]
        is False
    )
    assert (
        verify.compare([want[0] + np.array([0.0, 0.05], dtype=np.float32)], want)[1]
        is True
    )


@pytest.mark.parametrize(
    "got",
    [
        [np.array([[1.0, np.nan]], dtype=np.float32)],
        [np.array([[1.0, np.inf]], dtype=np.float32)],
        [np.ones((2, 1), dtype=np.float32)],  # wrong shape
        [np.ones((1, 2), dtype=np.float32)] * 2,  # wrong number of outputs
        [],
    ],
    ids=["nan", "inf", "shape", "count", "none"],
)
def test_compare_fails_on_nan_infinity_and_a_different_shape_or_count(got):
    assert verify.compare(got, [np.ones((1, 2), dtype=np.float32)])[1] is False


@needs_tools
def test_a_wrong_weight_in_the_compiled_program_is_caught(monkeypatch):
    """Damage the first stored weight of the imported text: every row must now fail."""
    real = verify.import_text

    def damaged(model, x, frontend):
        text = real(model, x, frontend)
        start = text.index('"0x04000000') + len('"0x04000000')
        return (
            text[:start] + "0000e040" + text[start + 8 :]
        )  # the first weight becomes 7.0

    monkeypatch.setattr(verify, "import_text", damaged)
    rows = verify.verify_case(TWO_LAYER, quick=True)
    assert rows and not any(r.ok for r in rows if r.input == "random")


@needs_tools
def test_the_command_passes_and_reports_failure_with_the_exit_code(monkeypatch, capsys):
    assert verify.main(["--case", "toy-mlp", "--quick"]) == 0
    assert "toy-mlp" in capsys.readouterr().out

    real = verify.compile_and_run
    monkeypatch.setattr(
        verify, "compile_and_run", lambda *a, **k: [r + 1 for r in real(*a, **k)]
    )
    assert verify.main(["--case", "toy-mlp", "--quick"]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "FAILED" in out


def test_a_missing_compiler_is_reported_not_a_traceback(monkeypatch, capsys):
    monkeypatch.setattr(execute, "FORGE_OPT", None)
    assert verify.main(["--quick"]) == 1
    assert "forge-opt not found" in capsys.readouterr().err


def test_each_configuration_is_compiled_and_each_input_run(monkeypatch):
    """The level and budget of a row must be the ones the compiler is given."""
    calls = []

    def record(text, x, level, budget):
        calls.append((level, budget, float(x.sum())))
        return []

    monkeypatch.setattr(verify, "compile_and_run", record)
    rows = verify.verify_case(TWO_LAYER, quick=True)
    assert {(c[0], c[1]) for c in calls} == set(verify.QUICK_CONFIGS)
    assert {(r.level, r.budget) for r in rows} == set(verify.QUICK_CONFIGS)
    assert len(calls) == len(rows) == 2 * 3 * 2  # front ends x configurations x inputs
    assert len({c[2] for c in calls}) == 2  # the two inputs reach the compiler


def test_the_onnx_front_end_really_goes_through_onnx():
    model = TWO_LAYER.make()
    x = torch.zeros(*TWO_LAYER.shape)
    from_torch, from_onnx = (verify.import_text(model, x, f) for f in ("torch", "onnx"))
    assert (
        from_torch != from_onnx
    )  # the weights are named differently, so the text differs
    assert "forge.matmul" in from_onnx and "func.func @main" in from_onnx


@pytest.mark.parametrize(
    "configs", [verify.CONFIGS, verify.QUICK_CONFIGS], ids=["full", "quick"]
)
def test_the_small_tile_budget_is_exercised_at_both_loop_levels(configs):
    """Without it these small problems fit one tile, and edges, partial tiles and masks go untested."""
    assert ("tile", 4096) in configs and ("vectorize", 4096) in configs


def test_the_full_set_also_covers_the_default_budget_and_every_level():
    assert {level for level, _ in verify.CONFIGS} == set(execute.LEVELS)
    assert ("tile", None) in verify.CONFIGS and ("vectorize", None) in verify.CONFIGS


@pytest.mark.parametrize("case", verify.CASES, ids=lambda c: c.name)
def test_a_case_has_the_same_weights_every_time(case):
    first, second = case.make(), case.make()
    assert all(
        torch.equal(a, b)
        for a, b in zip(first.parameters(), second.parameters(), strict=True)
    )
    assert any(p.abs().sum() > 0 for p in first.parameters())


@needs_tools
def test_the_harness_gives_the_same_numbers_on_every_run():
    first = [r.tolerance_used for r in verify.verify_case(verify.CASES[0], quick=True)]
    second = [r.tolerance_used for r in verify.verify_case(verify.CASES[0], quick=True)]
    assert first == second
