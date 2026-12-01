"""Lowered code, run on the CPU, computes what PyTorch computes.

The model is imported, optionally sent through the pass pipeline, lowered to linalg and run with
mlir-runner (see run_mlir.py). Every forge op is exercised: matmul, linear, add, relu, transpose,
reshape, conv2d (including a batch of two, which the pipeline leaves as a convolution) and, through
the pipeline, im2col. The tests need the built compiler and LLVM's mlir-opt and mlir-runner, and
are skipped without them.
"""

import re

import numpy as np
import pytest
import torch
from run_mlir import AVAILABLE, execute
from test_numerics import FORGE_OPT, MODELS, _forge_opt, _model

from forge_importer import import_module

pytestmark = pytest.mark.skipif(
    not (AVAILABLE and FORGE_OPT.exists()),
    reason="needs `just build` and LLVM's mlir-runner",
)


def _lower(text: str, *flags: str) -> str:
    return _forge_opt(text, *flags, "--convert-forge-to-linalg")


def _check(lowered: str, model: torch.nn.Module, x: torch.Tensor) -> None:
    (result,) = execute(lowered, x.numpy())
    np.testing.assert_allclose(result, model(x).detach().numpy(), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize(("layers", "shape"), MODELS)
def test_the_importer_output_runs_correctly_once_lowered(layers, shape):
    """No other pass first: forge.conv2d, forge.linear is absent, matmul + add + relu as written."""
    model, x = _model(layers), torch.randn(*shape)
    _check(_lower(import_module(model, x)), model, x)


@pytest.mark.parametrize(("layers", "shape"), MODELS)
def test_the_pipeline_output_runs_correctly_once_lowered(layers, shape):
    """Rewritten convolutions (im2col, reshape, transpose), fused linears with tiles."""
    model, x = _model(layers), torch.randn(*shape)
    _check(_lower(import_module(model, x), "--forge-pipeline"), model, x)


def test_nothing_of_the_forge_dialect_is_left():
    """No forge op remains. The tile attributes on the matmuls are meant to stay."""
    layers, shape = MODELS[0].values
    text = _lower(
        import_module(_model(layers), torch.randn(*shape)), "--forge-pipeline"
    )
    assert not re.search(r"= forge\.", text)
    assert "forge.tile" in text


def test_the_comparison_can_fail():
    """A check that cannot fail proves nothing: change one stored weight and the output moves."""
    model, x = _model([torch.nn.Linear(10, 16)]), torch.randn(8, 10)
    text = _lower(import_module(model, x))
    good = execute(text, x.numpy())[0]
    np.testing.assert_allclose(good, model(x).detach().numpy(), rtol=1e-4, atol=1e-4)

    header = '"0x04000000'
    start = text.index(header) + len(header)
    damaged = (
        text[:start] + "0000803f" + text[start + 8 :]
    )  # the first weight becomes 1.0
    assert not np.allclose(execute(damaged, x.numpy())[0], good, atol=1e-3)
