"""The kernel benchmark (forge_importer.bench and tools/forge-bench).

A benchmark that times the wrong thing, or code that is wrong, gives numbers that look fine. These
tests check what the numbers are made of: that only the kernel is timed, that the optimizer cannot
delete the work, that a wrong result is an error, and that the FLOP counts are right. The tests
that run code need the built compiler and forge-bench, and are skipped without them.
"""

import json
import re
import subprocess

import numpy as np
import pytest
import torch

from forge_importer import bench, execute, import_module

AVAILABLE = (
    execute.AVAILABLE
    and execute.FORGE_BENCH is not None
    and execute.FORGE_BENCH.exists()
)
needs_tools = pytest.mark.skipif(
    not AVAILABLE, reason="needs `just build` (forge-bench) and LLVM"
)


def _kernel(n: int) -> tuple[str, torch.Tensor, np.ndarray]:
    model = bench._seeded(bench.MatMul(n))
    x = torch.randn(n, n, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        want = model(x).double().numpy()
    return import_module(model, x), x, want


def _measure(n: int, level: str = "pipeline", **kwargs) -> float:
    text, x, want = _kernel(n)
    return bench.measure(text, x.numpy(), want, level, **kwargs)


def test_every_kernel_has_the_same_weights_every_time():
    for k in bench.KERNELS:
        first, second = k.build(), k.build()
        params = list(zip(first.parameters(), second.parameters(), strict=True))
        assert params and all(torch.equal(a, b) for a, b in params), k.name


def test_the_flop_counts_are_right():
    for k in bench.KERNELS:
        model = k.build()
        out = model(torch.zeros(*k.shape))
        if k.name.startswith("conv2d"):
            assert k.flops == 2 * out.numel() * model.in_channels * 9, k.name
        elif k.name.startswith("matmul"):
            assert k.flops == 2 * out.numel() * k.shape[1], k.name
        else:  # linear: the matmul, then a bias add and a relu on every element
            assert k.flops == 2 * out.numel() * k.shape[1] + 2 * out.numel(), k.name


def test_the_kernel_list_covers_what_the_task_asks_for():
    names = " ".join(k.name for k in bench.KERNELS)
    assert "matmul" in names and "linear+bias+relu" in names and "conv2d" in names
    assert (
        "im2col" in names and "direct" in names
    )  # both ways a convolution is compiled
    assert [c.column for c in bench.CONFIGS][:3] == ["untiled", "tiled", "vectorized"]


@needs_tools
@pytest.mark.parametrize("level", ["pipeline", "tile", "vectorize"])
def test_every_level_gives_a_time_for_the_right_result(level):
    seconds = _measure(64, level)
    assert 1e-6 < seconds < 0.05  # 64 x 64 x 64: microseconds to a few milliseconds


@needs_tools
def test_only_the_kernel_is_timed_not_the_compilation():
    """Compiling, JIT and start-up take a tenth of a second or more; a call, microseconds."""
    assert _measure(64) < 0.01


@needs_tools
def test_the_time_grows_with_the_work():
    """Eight times the multiply-adds must cost several times as much. If the optimizer had removed
    the kernel, or only part of it, the two would cost the same."""
    small, large = _measure(64), _measure(128)
    assert 3 < large / small < 30


@needs_tools
def test_the_optimization_level_reaches_llvm():
    assert _measure(64, llvm_opt=0) > 1.5 * _measure(64, llvm_opt=3)


@needs_tools
@pytest.mark.parametrize(
    "wrong",
    [
        lambda w: w + 0.01,  # every element slightly off
        lambda w: w[
            ::-1
        ].copy(),  # the right numbers in the wrong places: the plain sum is equal
        lambda w: w.T.copy(),
    ],
    ids=["offset", "reversed", "transposed"],
)
def test_a_wrong_result_is_an_error_not_a_row(wrong):
    text, x, want = _kernel(64)
    with pytest.raises(bench.BenchError, match="wrong result"):
        bench.measure(text, x.numpy(), wrong(want), "tile")


@needs_tools
def test_a_wrong_weight_is_caught_by_the_check():
    """The same, from the other side: damage the program, keep PyTorch's answer."""
    text, x, want = _kernel(64)
    start = text.index('"0x04000000') + len('"0x04000000')
    damaged = (
        text[:start] + "0000e040" + text[start + 8 :]
    )  # the first weight becomes 7.0
    with pytest.raises(bench.BenchError, match="wrong result"):
        bench.measure(damaged, x.numpy(), want, "tile")


def _kernel_file(tmp_path, n: int = 64):
    text, x, _ = _kernel(n)
    program = execute._driver(
        execute.lower(text, "pipeline"), x.numpy(), "run", "forge_sink"
    )
    path = tmp_path / "kernel.mlir"
    execute._run(
        [execute.MLIR_OPT, "-", *execute.LOWER_TO_LLVM, "-o", path], stdin=program
    )
    return path


@needs_tools
def test_forge_bench_reports_the_minimum_the_median_and_how_it_measured(tmp_path):
    out = subprocess.run(
        [str(execute.FORGE_BENCH), str(_kernel_file(tmp_path)), "--reps=5", f"--lib={execute.RUNNER_LIBS_C}"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    result = json.loads(out.stdout)
    assert 0 < result["min_s"] <= result["median_s"] < 0.01
    assert result["reps"] == 5 and result["calls_per_rep"] >= 1 and "sum" not in result


@needs_tools
def test_the_kernel_stays_a_call_so_the_optimizer_cannot_specialize_it_to_its_input(
    tmp_path,
):
    out = subprocess.run(
        [str(execute.FORGE_BENCH), str(_kernel_file(tmp_path)), "--reps=1", "--min-time=0", "--dump-ir"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    run = out.stderr.split("define", 1)[
        1:
    ]  # the function bodies, after the first `define`
    assert any(re.search(r"call .*@forge_main", body) for body in run)


@needs_tools
def test_forge_bench_reports_bad_input_with_a_message_and_exit_1(tmp_path):
    tool = str(execute.FORGE_BENCH)
    missing = subprocess.run(
        [tool, str(tmp_path / "none.mlir")], capture_output=True, text=True, check=False
    )
    assert missing.returncode == 1 and "cannot read" in missing.stderr
    empty = tmp_path / "empty.mlir"
    empty.write_text("module {}\n")
    no_entry = subprocess.run(
        [tool, str(empty)], capture_output=True, text=True, check=False
    )
    assert no_entry.returncode == 1 and "no function run" in no_entry.stderr


def test_each_configuration_reaches_the_compiler(monkeypatch):
    calls = []

    def record(text, x, want, level, llvm_opt=3, budget=None, fuse=True):
        calls.append((level, budget, fuse))
        return 1e-3

    monkeypatch.setattr(bench, "measure", record)
    monkeypatch.setattr(bench, "torch_time", lambda *a: 1e-3)
    bench.run_kernel(bench.KERNELS[0])
    assert calls == [(c.level, c.budget, c.fuse) for c in bench.CONFIGS]
    assert ("vectorize", bench.SMALL_TILES, True) in calls
    assert ("vectorize", None, True) in calls

    calls.clear()
    bench.run_kernel(bench.KERNELS[4], configs=bench.ABLATION)  # a fused linear
    assert calls == [(c.level, c.budget, c.fuse) for c in bench.ABLATION]


def test_a_wrong_result_stops_the_benchmark_but_a_failed_compile_does_not(monkeypatch):
    monkeypatch.setattr(bench, "torch_time", lambda *a: 1e-3)

    def fail(*a, **k):
        raise bench.BenchError("forge-bench timed out after 180 s")

    monkeypatch.setattr(bench, "measure", fail)
    row = bench.run_kernel(bench.KERNELS[0])
    assert set(row.seconds.values()) == {"failed"} and row.gflops("untiled") is None

    def wrong(*a, **k):
        raise bench.BenchError("wrong result: sum 1, PyTorch gives 2")

    monkeypatch.setattr(bench, "measure", wrong)
    with pytest.raises(bench.BenchError, match="wrong result"):
        bench.run_kernel(bench.KERNELS[0])


def test_the_table_reports_gflops_and_the_best_over_untiled():
    row = bench.Row(
        "matmul 64x64x64",
        flops=2_000_000_000,
        seconds={
            "untiled": 1.0,
            "tiled": 0.5,
            "vectorized": "failed",
            "vec, small tiles": 0.1,
        },
        torch_seconds=0.01,
    )
    table = bench.format_table([row])
    line = table.splitlines()[-1]
    assert (
        "2.00" in line and "4.00" in line and "20.00" in line
    )  # GFLOP/s of the three that ran
    assert (
        "failed" in line and "10.0x" in line and "200.0" in line
    )  # best / untiled, PyTorch
    assert row.gflops("vectorized") is None


def test_a_missing_forge_bench_says_what_to_do(monkeypatch, capsys):
    monkeypatch.setattr(execute, "FORGE_BENCH", None)
    assert bench.main(["--quick"]) == 1
    assert "forge-bench not found" in capsys.readouterr().err


@needs_tools
def test_a_filter_that_matches_nothing_is_reported(capsys):
    assert bench.main(["--kernel", "no-such-kernel"]) == 1
    assert "no kernel matches" in capsys.readouterr().err


def test_the_ablation_crosses_fusion_with_the_other_steps_at_one_tile_size():
    unfused = [c for c in bench.ABLATION if not c.fuse]
    fused = [c for c in bench.ABLATION if c.fuse]
    assert (
        [c.level for c in unfused]
        == [c.level for c in fused]
        == ["pipeline", "tile", "vectorize"]
    )
    assert {c.budget for c in bench.ABLATION} == {bench.SMALL_TILES}
    assert len({c.column for c in bench.ABLATION}) == len(
        bench.ABLATION
    )  # distinct columns


def test_the_ablation_covers_the_kernels_where_fusion_applies_and_only_those():
    names = [k.name for k in bench.ABLATION_KERNELS]
    assert names and all(n.startswith("linear") or "im2col" in n for n in names)
    assert not any(n.startswith("matmul") or "direct" in n for n in names)


@needs_tools
def test_the_heap_of_a_call_is_counted_and_nothing_is_left_behind():
    text, x, _ = _kernel(64)
    h = bench.heap(text, x.numpy(), "pipeline")
    assert h["allocations"] >= 1 and h["leaked_bytes"] == 0
    assert h["allocated_bytes"] >= 64 * 64 * 4  # at least the result
    assert h["peak_bytes"] <= h["allocated_bytes"]


@needs_tools
def test_without_the_deallocation_pass_every_call_leaks_its_buffers():
    """What this pass is for: it is the difference between a program that frees and one that does not."""
    text, x, _ = _kernel(64)
    leaky = [f for f in execute.LOWER_TO_LLVM if f != "--buffer-deallocation-pipeline"]
    program = execute._driver(
        execute.lower(text, "pipeline"), x.numpy(), "run", "forge_sink"
    )
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "leaky.mlir"
        execute._run([execute.MLIR_OPT, "-", *leaky, "-o", path], stdin=program)
        out = subprocess.run(
            [str(execute.FORGE_BENCH), str(path), "--memory", "--reps=1", "--min-time=0",
             f"--lib={execute.RUNNER_LIBS_C}"],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
    assert json.loads(out.stdout)["leaked_bytes"] > 0
    assert bench.heap(text, x.numpy(), "pipeline")["leaked_bytes"] == 0


def test_without_fusion_the_pipeline_runs_the_same_passes_minus_fusion():
    flags = execute.pipeline_flags(4096, fuse=False)
    assert flags == [
        "--forge-im2col",
        "--forge-tile=budget=4096",
        "--forge-memory-plan",
    ]
    assert execute.pipeline_flags(4096) == ["--forge-pipeline=budget=4096"]
    assert execute.flags_for("pipeline", fuse=False)[:3] == execute.pipeline_flags(
        fuse=False
    )
    assert execute.flags_for("lower", fuse=False) == ["--convert-forge-to-linalg"]
