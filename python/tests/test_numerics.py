"""Numbers, not text: models imported and rewritten by the compiler still compute what PyTorch
computes. Each text is evaluated with the numpy interpreter in forge_eval.py.

These tests run the built compiler (build/bin/forge-opt), so they are skipped until it exists.
"""

import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from forge_eval import evaluate
from torch import nn

from forge_importer import import_module

FORGE_OPT = Path(__file__).resolve().parents[2] / "build" / "bin" / "forge-opt"
pytestmark = pytest.mark.skipif(not FORGE_OPT.exists(), reason="run `just build` first")


def _forge_opt(text: str, *flags: str) -> str:
    done = subprocess.run(
        [FORGE_OPT, "-", *flags], input=text, capture_output=True, text=True, check=True
    )
    return done.stdout


def _model(layers: list[nn.Module], seed: int = 0) -> nn.Module:
    torch.manual_seed(seed)
    return nn.Sequential(*layers).eval()


def _check(text: str, model: nn.Module, x: torch.Tensor) -> None:
    (result,) = evaluate(text, x.numpy())
    expected = model(x).detach().numpy()
    np.testing.assert_allclose(result, expected, rtol=1e-4, atol=1e-4)


# (id, layers, input shape)
MODELS = [
    pytest.param(
        [nn.Linear(10, 16), nn.ReLU(), nn.Linear(16, 4)], (8, 10), id="two-layer-mlp"
    ),
    pytest.param([nn.Conv2d(3, 4, 3, padding=1)], (1, 3, 8, 8), id="conv-padding"),
    pytest.param(
        [nn.Conv2d(2, 5, (3, 2), stride=(2, 1), padding=(1, 0))],
        (1, 2, 9, 7),
        id="conv-rectangular-kernel-mixed-stride",
    ),
    pytest.param(
        [nn.Conv2d(1, 2, 3, stride=3)], (1, 1, 8, 8), id="conv-stride-rounds-down"
    ),
    pytest.param([nn.Conv2d(4, 3, 1)], (1, 4, 6, 6), id="conv-1x1"),
    pytest.param([nn.Conv2d(3, 4, 3, bias=False)], (1, 3, 8, 8), id="conv-no-bias"),
    pytest.param(
        [nn.Conv2d(1, 2, 3, padding=1), nn.ReLU(), nn.Conv2d(2, 3, 3, stride=2)],
        (1, 1, 8, 8),
        id="conv-relu-conv",
    ),
    pytest.param([nn.Conv2d(3, 4, 3, padding=1)], (2, 3, 8, 8), id="conv-batch-of-two"),
]


@pytest.mark.parametrize(("layers", "shape"), MODELS)
def test_the_importer_text_computes_what_pytorch_does(layers, shape):
    model, x = _model(layers), torch.randn(*shape)
    _check(import_module(model, x), model, x)


@pytest.mark.parametrize(("layers", "shape"), MODELS)
def test_im2col_keeps_the_numbers(layers, shape):
    model, x = _model(layers), torch.randn(*shape)
    _check(_forge_opt(import_module(model, x), "--forge-im2col"), model, x)


@pytest.mark.parametrize(("layers", "shape"), MODELS)
def test_the_whole_pipeline_keeps_the_numbers(layers, shape):
    """Rewrite, fuse, tile and plan: the attributes change nothing about the values."""
    model, x = _model(layers), torch.randn(*shape)
    _check(_forge_opt(import_module(model, x), "--forge-pipeline"), model, x)


def test_a_single_image_conv_is_rewritten_and_a_batch_is_not():
    single = import_module(_model([nn.Conv2d(3, 4, 3)]), torch.zeros(1, 3, 8, 8))
    batch = import_module(_model([nn.Conv2d(3, 4, 3)]), torch.zeros(2, 3, 8, 8))
    assert "forge.conv2d" not in _forge_opt(single, "--forge-im2col")
    assert "forge.conv2d" in _forge_opt(batch, "--forge-im2col")


def test_the_comparison_can_fail():
    """A check that cannot fail proves nothing: change one stored weight and it must."""
    model, x = _model([nn.Conv2d(3, 4, 3, padding=1)]), torch.randn(1, 3, 8, 8)
    text = _forge_opt(import_module(model, x), "--forge-im2col")
    (good,) = evaluate(text, x.numpy())
    np.testing.assert_allclose(good, model(x).detach().numpy(), rtol=1e-4, atol=1e-4)

    header = '"0x04000000'
    start = text.index(header) + len(header)
    damaged = (
        text[:start] + "0000803f" + text[start + 8 :]
    )  # the first weight becomes 1.0
    (bad,) = evaluate(damaged, x.numpy())
    assert not np.allclose(bad, good, atol=1e-3)
