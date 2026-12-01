"""`forge-demo`: the one-command tour. It is documentation that runs, so what it prints must be
true: the counts are checked against the IR, and a mismatch with PyTorch must be reported.
The tests that run the compiler need the built forge-opt and LLVM's mlir tools."""

import re

import numpy as np
import pytest

from forge_importer import demo, execute

needs_tools = pytest.mark.skipif(
    not execute.AVAILABLE, reason="needs `just build` and LLVM"
)

TEXT = """func.func @main(%arg0: tensor<2x2xf32>) -> tensor<2x2xf32> attributes {forge.arena_size = 64 : i64} {
  %0 = forge.const dense<1.0> : tensor<2x2xf32>
  %1 = forge.matmul %arg0, %0 {forge.tile = array<i64: 16, 16, 16>} : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  %2 = forge.relu %1 : tensor<2x2xf32>
  return %2 : tensor<2x2xf32>
}

{-#
  dialect_resources: {
    builtin: {
      forge.fake_op: "0x00"
    }
  }
#-}
"""


def test_only_operations_are_counted_not_attributes_or_the_trailer():
    counts = demo.op_counts(TEXT)
    assert counts == {
        "func.func": 1,
        "forge.const": 1,
        "forge.matmul": 1,
        "forge.relu": 1,
    }


def test_the_op_summary_lists_the_most_common_kinds_and_counts_the_rest():
    assert demo.count_line(TEXT) == "forge.const x1, forge.matmul x1, forge.relu x1"
    assert demo.count_line(TEXT, limit=1) == "forge.const x1 (+2 other kinds)"


def test_the_excerpt_keeps_to_its_focus_cuts_long_lines_and_says_how_many_it_left_out():
    only = demo.excerpt(TEXT, ("forge.relu",))
    assert only == ["%2 = forge.relu %1 : tensor<2x2xf32>"]
    everything = demo.excerpt(TEXT, n=1)
    assert (
        everything[0].startswith("%1 = forge.matmul") and everything[-1] == "... 1 more"
    )
    assert all(len(line) <= demo.LINE for line in demo.excerpt(TEXT))
    assert "forge.const" not in " ".join(demo.excerpt(TEXT))  # constants are noise


@needs_tools
@pytest.mark.parametrize("name", sorted(demo.DEMOS))
def test_the_demo_runs_every_stage_in_order_and_matches_pytorch(capsys, name):
    assert demo.main(["--model", name]) == 0
    out = capsys.readouterr().out
    stages = re.findall(r"^\[(\d)/7\]", out, re.MULTILINE)
    assert stages == [str(i) for i in range(1, 8)]
    assert out.rstrip().endswith("MATCH")
    assert "tile [Tm, Tn, Tk] of each matmul: [16, 16, 16]" in out
    assert re.search(r"all intermediates share one arena of \d+ bytes", out)


@needs_tools
@pytest.mark.parametrize("name", sorted(demo.DEMOS))
def test_each_stage_shows_the_operations_it_exists_to_show(capsys, name):
    assert demo.main(["--model", name]) == 0
    out = capsys.readouterr().out

    def section(n):
        return out.split(f"[{n}/7]")[1].split(f"[{n + 1}/7]")[0]

    assert "forge.linear" in section(2)
    assert "linalg.transpose" in section(3) and "scf.for" not in section(3)
    assert "scf.for" in section(4) and "linalg.matmul" in section(4)
    assert "scf.for" in section(5) and "vector.contract" in section(5)


@needs_tools
@pytest.mark.parametrize("name", sorted(demo.DEMOS))
def test_what_the_demo_says_about_each_stage_is_true(name):
    done, _, _ = demo.stages(demo.DEMOS[name], demo.BUDGET)
    forge, pipeline, linalg, loops, vector = (s.text for s in done)
    assert "forge.linear" not in forge and "forge.linear" in pipeline  # fusion happened
    assert "forge.add" not in pipeline and "forge.matmul" not in pipeline
    assert not re.search(
        r"^\s*(%\S+ = )?forge\.(matmul|linear|add|relu|conv2d)", linalg, re.MULTILINE
    )
    assert "scf.for" not in linalg and "scf.for" in loops
    assert (
        demo.op_counts(vector)["vector.contract"] == 2
    )  # one per matmul, in both models
    assert "vector.contract" not in loops
    loops_said = int(re.search(r"(\d+) loops", done[3].notes[0]).group(1))
    assert loops_said == loops.count("scf.for") > 0


@needs_tools
def test_the_staged_run_gives_what_the_one_call_gives():
    done, _, x = demo.stages(demo.DEMOS["mlp"], demo.BUDGET)
    staged = execute.execute(done[-1].text, x)[0]
    direct = execute.compile_and_run(
        done[0].text, x, level="vectorize", budget=demo.BUDGET
    )[0]
    assert np.array_equal(staged, direct)


@needs_tools
def test_the_demo_prints_the_same_thing_every_time(capsys):
    demo.main([])
    first = capsys.readouterr().out
    demo.main([])
    assert capsys.readouterr().out == first


@needs_tools
def test_a_default_size_tile_that_covers_everything_runs_with_no_loops(capsys):
    assert demo.main(["--budget", "49152"]) == 0
    out = capsys.readouterr().out
    assert "0 loops in all" in out and "MATCH" in out


@needs_tools
def test_out_writes_the_ir_of_every_stage(tmp_path, capsys):
    assert demo.main(["--out", str(tmp_path)]) == 0
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == [
        "1-forge.mlir",
        "2-pipeline.mlir",
        "3-linalg.mlir",
        "4-loops.mlir",
        "5-vector.mlir",
        "6-llvm.mlir",
    ]
    assert "forge.matmul" in (tmp_path / "1-forge.mlir").read_text()
    assert "forge.linear" in (tmp_path / "2-pipeline.mlir").read_text()
    assert "scf.for" in (tmp_path / "4-loops.mlir").read_text()
    assert "llvm.func" in (tmp_path / "6-llvm.mlir").read_text()
    # a stage file is a program: the compiler reads it back
    assert execute.forge_opt(
        (tmp_path / "2-pipeline.mlir").read_text(), "--convert-forge-to-linalg"
    )


@needs_tools
def test_the_demo_reports_a_wrong_result_and_exits_1(monkeypatch, capsys):
    real = execute.execute
    monkeypatch.setattr(
        execute, "execute", lambda text, x: [r + 0.01 for r in real(text, x)]
    )
    assert demo.main([]) == 1
    assert "MISMATCH" in capsys.readouterr().out


def test_a_missing_compiler_says_what_to_do(monkeypatch, capsys):
    monkeypatch.setattr(execute, "FORGE_OPT", None)
    assert demo.main([]) == 1
    assert "forge-opt not found" in capsys.readouterr().err
