"""`forge-run` and forge_importer.execute: the one-command path from a model to its numbers.

The tests that run code need the built compiler and LLVM's mlir-runner; they are skipped without.
Every failure the user can cause must end in a one-line message and exit code 1, never a traceback.
"""

import numpy as np
import pytest
import torch
from torch import nn

from forge_importer import cli, execute, import_module

needs_tools = pytest.mark.skipif(
    not execute.AVAILABLE, reason="needs `just build` and LLVM"
)

MODEL_PY = """
import torch.nn as nn

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(40, 48)
        self.b = nn.Linear(48, 20)

    def forward(self, x):
        return self.b(nn.functional.relu(self.a(x)))
"""
# Small budgets, so the 40 x 48 x 20 problem is cut into several tiles (loops appear).
SMALL = ["--budget", "4096", "--acc-budget", "4096"]


@pytest.fixture
def model_py(tmp_path):
    path = tmp_path / "net.py"
    path.write_text(MODEL_PY)
    return str(path)


@pytest.fixture
def model_onnx(tmp_path):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(40, 48), nn.ReLU(), nn.Linear(48, 20)).eval()
    path = tmp_path / "net.onnx"
    torch.onnx.export(
        model, torch.randn(4, 40), str(path), dynamo=False, opset_version=17
    )
    return str(path)


def run(capsys, *args):
    code = cli.main(list(args))
    out = capsys.readouterr()
    return code, out.out, out.err


@needs_tools
@pytest.mark.parametrize("level", execute.LEVELS)
def test_a_torch_model_matches_pytorch_at_every_level(capsys, model_py, level):
    code, out, err = run(
        capsys, model_py, "--input-shape", "4,40", "--check", "--opt-level", level
    )
    assert code == 0, err
    assert "output 0: shape [4, 20]" in out
    assert "check: matches PyTorch" in out


@needs_tools
def test_an_onnx_model_runs_and_takes_its_input_shape_from_the_file(capsys, model_onnx):
    code, out, err = run(capsys, model_onnx)
    assert code == 0, err
    assert "output 0: shape [4, 20]" in out


@needs_tools
def test_an_onnx_file_that_lists_its_weights_as_inputs_still_has_one_input(
    capsys, tmp_path
):
    torch.manual_seed(0)
    path = tmp_path / "old.onnx"
    torch.onnx.export(
        nn.Linear(40, 8).eval(), torch.randn(4, 40), str(path), dynamo=False,
        opset_version=17, keep_initializers_as_inputs=True,
    )  # fmt: skip
    code, out, err = run(capsys, str(path))
    assert code == 0, err
    assert "output 0: shape [4, 8]" in out


@needs_tools
def test_the_seed_picks_the_input(capsys, model_py):
    base = [model_py, "--input-shape", "4,40"]
    same = [run(capsys, *base, "--seed", "3")[1] for _ in range(2)]
    assert same[0] == same[1]
    assert run(capsys, *base, "--seed", "4")[1] != same[0]


@needs_tools
def test_the_check_can_fail(capsys, monkeypatch, model_py):
    """If the compiled code were wrong, --check must say so and exit 1."""
    real = cli.compile_and_run
    monkeypatch.setattr(cli, "compile_and_run", lambda *a: [r + 0.01 for r in real(*a)])
    code, _, err = run(capsys, model_py, "--input-shape", "4,40", "--check")
    assert code == 1
    assert "differs from PyTorch" in err


@needs_tools
def test_emit_stops_at_the_stage_asked_for(capsys, model_py):
    base = [model_py, "--input-shape", "4,40"]
    forge = run(capsys, *base, "--emit", "forge")[1]
    assert "forge.matmul" in forge and "linalg" not in forge
    linalg = run(capsys, *base, "--opt-level", "lower", "--emit", "linalg")[1]
    assert "linalg.matmul" in linalg and "forge." not in linalg
    llvm = run(capsys, *base, "--emit", "llvm")[1]
    assert "llvm.func @main" in llvm and "linalg." not in llvm


@needs_tools
def test_each_level_does_more_than_the_one_before(capsys, model_py):
    def ir(level):
        return run(capsys, model_py, "--input-shape", "40,40", *SMALL, "--opt-level", level,
                   "--emit", "linalg")[1]  # fmt: skip

    lower, pipeline, tile, vectorize = (ir(level) for level in execute.LEVELS)
    assert "forge.tile" not in lower and "forge.tile" in pipeline
    assert "scf.for" not in pipeline and "scf.for" in tile
    assert "vector.contract" not in tile and "vector.contract" in vectorize


@needs_tools
@pytest.mark.parametrize(
    ("budgets", "tile"),
    [
        ([], "64, 32, 64"),
        (["--budget", "4096"], "16, 16, 16"),
        (["--acc-budget", "4096"], "32, 32, 32"),
    ],
)
def test_the_budget_options_reach_the_tile_choice(capsys, model_py, budgets, tile):
    ir = run(capsys, model_py, "--input-shape", "40,40", *budgets, "--opt-level", "pipeline",
             "--emit", "linalg")[1]  # fmt: skip
    assert f"forge.tile = array<i64: {tile}>" in ir


@needs_tools
def test_a_model_with_no_weights_file_part_needs_no_trailer_of_its_own():
    """relu alone has no weights, so the input resource creates the trailer."""
    x = torch.randn(3, 5)
    text = import_module(nn.ReLU().eval(), x)
    assert "dialect_resources" not in text
    (result,) = execute.compile_and_run(text, x.numpy())
    assert np.allclose(result, torch.relu(x).numpy(), rtol=1e-5)


def test_an_unknown_level_is_refused():
    with pytest.raises(ValueError, match="unknown level"):
        execute.flags_for("O3")


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--input-shape", "4,40"], "does not exist"),
        (["net.py"], "--input-shape is required"),
        (
            ["net.py", "--input-shape", "4,40", "--emit", "forge", "--check"],
            "cannot be combined",
        ),
        (["net.txt"], "expected a .onnx or .py"),
        (["net.onnx", "--check"], "needs a .py model"),
    ],
)
def test_bad_requests_end_in_one_line_and_exit_1(
    capsys, tmp_path, monkeypatch, args, message
):
    monkeypatch.chdir(tmp_path)
    for name in ("net.py", "net.txt", "net.onnx"):
        (tmp_path / name).write_text(MODEL_PY if name == "net.py" else "")
    if args[0].startswith("--"):
        args = ["gone.py", *args]
    code, _, err = run(capsys, *args)
    assert code == 1
    assert message in err and "Traceback" not in err and err.startswith("forge-run:")


@pytest.mark.parametrize("shape", ["0,4", "a,b", "", "4,-1"])
def test_a_bad_input_shape_is_an_argument_error(model_py, shape):
    with pytest.raises(SystemExit) as e:
        cli.main([model_py, "--input-shape", shape])
    assert e.value.code == 2


def test_an_unsupported_op_is_reported_not_traceback(capsys, tmp_path):
    path = tmp_path / "bad.py"
    path.write_text("import torch.nn as nn\nclass Bad(nn.Sigmoid):\n    pass\n")
    code, _, err = run(capsys, str(path), "--input-shape", "2,3")
    assert code == 1 and err.startswith("forge-run:")


def test_a_file_with_no_module_class_is_reported(capsys, tmp_path):
    path = tmp_path / "empty.py"
    path.write_text("x = 1\n")
    code, _, err = run(capsys, str(path), "--input-shape", "2,3")
    assert code == 1 and "defines no nn.Module" in err


def test_a_missing_compiler_says_what_to_do(capsys, monkeypatch, model_py):
    monkeypatch.setattr(execute, "FORGE_OPT", None)
    code, _, err = run(capsys, model_py, "--input-shape", "4,40")
    assert code == 1
    assert "forge-opt not found" in err and "just build" in err
