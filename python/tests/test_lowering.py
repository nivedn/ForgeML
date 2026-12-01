"""Lowered code, run on the CPU, computes what PyTorch computes.

The model is imported, optionally sent through the pass pipeline, lowered to linalg and run with
mlir-runner (see forge_importer/execute.py). Every forge op is exercised: matmul, linear, add, relu, transpose,
reshape, conv2d (including a batch of two, which the pipeline leaves as a convolution) and, through
the pipeline, im2col. The tests need the built compiler and LLVM's mlir-opt and mlir-runner, and
are skipped without them.
"""

import re

import numpy as np
import pytest
import torch
from test_numerics import FORGE_OPT, MODELS, _forge_opt, _model
from torch import nn

from forge_importer import import_module
from forge_importer.execute import AVAILABLE, execute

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


# --- tiled code ------------------------------------------------------------

SMALL_TILES = "--forge-pipeline=budget=4096 acc-budget=4096"  # tiles of 16 x 16 x 16


def _tiled(text: str) -> str:
    return _forge_opt(text, "--convert-forge-to-linalg", "--forge-apply-tiling")


def _retile(text: str, tile: tuple[int, int, int]) -> str:
    """The same IR with every forge.tile replaced: tile sizes the budget would not pick."""
    return re.sub(
        r"forge\.tile = array<i64: \d+, \d+, \d+>",
        f"forge.tile = array<i64: {tile[0]}, {tile[1]}, {tile[2]}>",
        text,
    )


TILED_MODELS = [
    pytest.param(
        [nn.Linear(40, 48), nn.ReLU(), nn.Linear(48, 20)], (40, 40), id="ragged-mlp"
    ),
    pytest.param([nn.Linear(40, 48)], (2, 20, 40), id="three-dimensional-input"),
    pytest.param([nn.Linear(40, 48), nn.ReLU()], (40, 40), id="linear-relu"),
    pytest.param(
        [nn.Conv2d(3, 8, 3, padding=1), nn.ReLU()], (1, 3, 16, 16), id="conv-relu"
    ),
    pytest.param(
        [nn.Conv2d(2, 6, 3, stride=2), nn.ReLU(), nn.Conv2d(6, 4, 3, padding=1)],
        (1, 2, 19, 19),
        id="two-convs",
    ),
]


@pytest.mark.parametrize(("layers", "shape"), TILED_MODELS)
def test_tiled_code_computes_the_same_numbers(layers, shape):
    """Several tiles along each dimension, the last one partial: the loops must change nothing."""
    model, x = _model(layers), torch.randn(*shape)
    tiled = _tiled(_forge_opt(import_module(model, x), SMALL_TILES))
    assert "scf.for" in tiled
    _check(tiled, model, x)


@pytest.mark.parametrize(
    "tile",
    [(8, 32, 16), (32, 8, 8), (16, 16, 40), (40, 16, 16), (48, 64, 8), (5, 7, 3)],
    ids=lambda t: "x".join(map(str, t)),
)
def test_tiles_that_are_not_square_or_do_not_divide_the_problem(tile):
    """M and N and K are different (40, 64, 40), so swapping two of them would show."""
    model, x = _model([nn.Linear(40, 64), nn.ReLU()]), torch.randn(40, 40)
    text = _retile(_forge_opt(import_module(model, x), "--forge-pipeline"), tile)
    _check(_tiled(text), model, x)


def test_a_tile_that_covers_the_problem_adds_no_loop():
    model, x = _model([nn.Linear(10, 16), nn.ReLU()]), torch.randn(8, 10)
    tiled = _tiled(_forge_opt(import_module(model, x), "--forge-pipeline"))
    assert "scf.for" not in tiled and "forge.tile" not in tiled
    _check(tiled, model, x)


# --- vectorized code ---------------------------------------------------------


def _vectorized(text: str) -> str:
    return _forge_opt(
        text, "--convert-forge-to-linalg", "--forge-apply-tiling", "--forge-vectorize"
    )


@pytest.mark.parametrize(("layers", "shape"), TILED_MODELS)
def test_vectorized_code_computes_the_same_numbers(layers, shape):
    """Contractions and masks for the partial tiles: the vectors must change nothing."""
    model, x = _model(layers), torch.randn(*shape)
    vectorized = _vectorized(_forge_opt(import_module(model, x), SMALL_TILES))
    assert "vector.contract" in vectorized
    _check(vectorized, model, x)


@pytest.mark.parametrize(
    "tile",
    [(8, 32, 16), (32, 8, 8), (16, 16, 40), (40, 16, 16), (48, 64, 8), (5, 7, 3)],
    ids=lambda t: "x".join(map(str, t)),
)
def test_vectorized_tiles_that_are_not_square_or_do_not_divide_the_problem(tile):
    model, x = _model([nn.Linear(40, 64), nn.ReLU()]), torch.randn(40, 40)
    text = _retile(_forge_opt(import_module(model, x), "--forge-pipeline"), tile)
    _check(_vectorized(text), model, x)


def test_a_tile_that_covers_the_problem_is_one_unmasked_contraction():
    model, x = _model([nn.Linear(10, 16), nn.ReLU()]), torch.randn(8, 10)
    vectorized = _vectorized(_forge_opt(import_module(model, x), "--forge-pipeline"))
    assert "scf.for" not in vectorized and "vector.mask" not in vectorized
    assert "vector<8x10xf32>, vector<10x16xf32> into vector<8x16xf32>" in vectorized
    _check(vectorized, model, x)
