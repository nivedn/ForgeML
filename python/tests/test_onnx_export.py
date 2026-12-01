"""Both front ends on the example models.

Each model in examples/ is imported twice: directly from PyTorch, and through ONNX, exported with
the legacy TorchScript exporter (`dynamo=False`). The new torch.export-based exporter is not
used: it is the default from PyTorch 2.9 and may name or arrange things differently.
"""

import importlib.util
import inspect
import io
import re
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from test_importer import _conv_net_model, _counting, _resource_values
from torch import nn

from forge_importer import import_module, import_onnx

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"
LIT_INPUTS = ROOT / "test" / "Forge" / "Inputs"


def _example(filename: str) -> nn.Module:
    """The first nn.Module defined in examples/<filename>, with readable fixed weights."""
    spec = importlib.util.spec_from_file_location("example", EXAMPLES / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    classes = [
        c
        for _, c in inspect.getmembers(module, inspect.isclass)
        if c.__module__ == module.__name__ and issubclass(c, nn.Module)
    ]
    return _counting(classes[0]()).eval()


def _export(model: nn.Module, x: torch.Tensor) -> onnx.ModelProto:
    buffer = io.BytesIO()
    torch.onnx.export(model, (x,), buffer, dynamo=False, opset_version=17)
    return onnx.load_from_string(buffer.getvalue())


def _canonical(text: str) -> str:
    """The text with resource names replaced by r0, r1, ... in order of first use. The names
    are labels (PyTorch calls a weight p_fc1_weight, ONNX calls it fc1_weight), not meaning."""
    keys = list(dict.fromkeys(re.findall(r"dense_resource<(\w+)>", text)))
    for i, key in enumerate(keys):
        text = re.sub(rf"\b{key}\b", f"r{i}", text)
    return text


X = torch.zeros(8, 10)

# --- the exporter still gives the graphs the importer is built for ----------


@pytest.mark.parametrize(
    ("example", "ops"),
    [
        pytest.param("toy_mlp.py", ["Gemm", "Relu"], id="toy-mlp"),
        pytest.param("mlp_two_output.py", ["Gemm", "Relu"], id="two-output"),
        pytest.param("linear.py", ["MatMul"], id="linear-without-bias"),
    ],
)
def test_the_exporter_gives_the_expected_op_pattern(example, ops):
    """If a PyTorch upgrade changes what the exporter writes, this fails first and says so."""
    graph = _export(_example(example), X).graph
    assert [n.op_type for n in graph.node] == ops


# --- the same IR ------------------------------------------------------------


@pytest.mark.parametrize("example", ["toy_mlp.py", "mlp_two_output.py"])
def test_both_front_ends_give_the_same_ir(example):
    """Linear with a bias exports as Gemm(transB=1): the same transpose, matmul and add the
    PyTorch importer emits, with the same real weights."""
    model = _example(example)
    from_torch = import_module(model, X)
    from_onnx = import_onnx(_export(model, X))
    assert from_torch != from_onnx  # the resource names differ ...
    assert _canonical(from_torch) == _canonical(from_onnx)  # ... and nothing else does


def test_a_linear_without_bias_differs_by_exactly_the_transpose():
    """The legacy exporter transposes the weight itself and writes MatMul(x, W^T). The IR is
    then the PyTorch one without its forge.transpose, and the constant holds W^T."""
    model = _example("linear.py")
    from_torch = import_module(model, X)
    from_onnx = import_onnx(_export(model, X))

    assert "forge.transpose" in from_torch
    assert "forge.transpose" not in from_onnx

    matmul = r"forge\.matmul %arg0, %\d+ : (.*)"
    assert re.search(matmul, from_torch).group(1) == re.search(matmul, from_onnx).group(
        1
    )

    weight_torch = _resource_values(from_torch, "p_fc1_weight").reshape(32, 10)
    weight_onnx = _resource_values(from_onnx, "onnx__MatMul_4").reshape(10, 32)
    assert np.array_equal(weight_torch.T, weight_onnx)


def test_a_convolution_gives_the_same_ir_from_both_front_ends():
    """Conv, Relu, Conv exports as Conv, Relu, Conv, with pads and strides as attributes."""
    model = _conv_net_model().eval()
    with torch.no_grad():
        model[2].bias.add_(
            1.0
        )  # equal biases would make the exporter share one initializer
    x = torch.zeros(1, 1, 8, 8)
    exported = _export(model, x)
    assert [n.op_type for n in exported.graph.node] == ["Conv", "Relu", "Conv"]
    assert _canonical(import_module(model, x)) == _canonical(import_onnx(exported))


def test_equal_weights_are_shared_by_the_exporter_and_still_import():
    """Both convs of the fixture model have the bias [-0.125, 0.0]. The exporter keeps one
    initializer and an Identity for the other; the IR then has one bias constant, not two."""
    model = _conv_net_model().eval()
    x = torch.zeros(1, 1, 8, 8)
    exported = _export(model, x)
    assert [n.op_type for n in exported.graph.node] == [
        "Identity",
        "Conv",
        "Relu",
        "Conv",
    ]
    text = import_onnx(exported)
    assert text.count("forge.const") == 3  # PyTorch's IR has four
    assert text.count("forge.conv2d") == 2


# --- the lit fixtures come from the real exporter ---------------------------


@pytest.mark.parametrize(
    ("fixture", "example"),
    [
        pytest.param("onnx_toy_mlp.mlir", "toy_mlp.py", id="toy-mlp"),
        pytest.param("onnx_linear.mlir", "linear.py", id="linear-without-bias"),
    ],
)
def test_lit_input_matches_the_onnx_export(fixture, example):
    text = import_onnx(_export(_example(example), X))
    assert text == (LIT_INPUTS / fixture).read_text()
