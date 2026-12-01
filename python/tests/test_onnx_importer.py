"""Tests for forge_importer.import_onnx.

The ONNX models are built by hand with onnx.helper, so the tests need no exporter. The
strongest checks build the same model as a PyTorch test and require identical text.
"""

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from test_importer import TOY_MLP_IR, _assert_valid_ir

from forge_importer import UnsupportedOpError, import_onnx

LIT_INPUTS = Path(__file__).resolve().parents[2] / "test" / "Forge" / "Inputs"

# --- building models -------------------------------------------------------


def _init(name: str, array) -> onnx.TensorProto:
    return numpy_helper.from_array(np.asarray(array, dtype=np.float32), name)


def _counting(name: str, *shape: int) -> onnx.TensorProto:
    """Values (i - n/2) / 8, as the PyTorch tests' _counting helper makes them."""
    n = int(np.prod(shape))
    return _init(name, (np.arange(n).reshape(shape) - n / 2) / 8)


def _vi(name: str, shape, elem: int = TensorProto.FLOAT) -> onnx.ValueInfoProto:
    return helper.make_tensor_value_info(name, elem, shape)


def _model(nodes, inputs, outputs, inits=(), opset: int = 17) -> onnx.ModelProto:
    graph = helper.make_graph(nodes, "g", inputs, outputs, list(inits))
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])


def _gemm(a: str, b: str, c: str | None, out: str, **attrs) -> onnx.NodeProto:
    return helper.make_node("Gemm", [a, b] + ([c] if c else []), [out], **attrs)


def _mlp(w1, b1, w2, b2, x_shape, hidden, out) -> onnx.ModelProto:
    """Gemm(transB) - Relu - Gemm(transB): what PyTorch's two-layer MLP exports to."""
    return _model(
        [
            _gemm("x", w1.name, b1.name, "h", transB=1),
            helper.make_node("Relu", ["h"], ["r"]),
            _gemm("r", w2.name, b2.name, "y", transB=1),
        ],
        [_vi("x", x_shape)],
        [_vi("y", [x_shape[0], out])],
        [w1, b1, w2, b2],
    )


# --- the same text as the PyTorch importer ---------------------------------


def test_linear_relu_gives_the_pytorch_golden_text():
    model = _model(
        [
            _gemm("x", "w", "b", "h", transB=1),
            helper.make_node("Relu", ["h"], ["y"]),
        ],
        [_vi("x", [8, 10])],
        [_vi("y", [8, 32])],
        [_init("w", np.zeros((32, 10))), _init("b", np.zeros(32))],
    )
    assert import_onnx(model) == TOY_MLP_IR


def test_two_layer_mlp_gives_the_pytorch_lit_fixture():
    model = _mlp(
        _init("w1", np.zeros((16, 10))),
        _init("b1", np.zeros(16)),
        _init("w2", np.zeros((4, 16))),
        _init("b2", np.zeros(4)),
        [8, 10],
        16,
        4,
    )
    assert import_onnx(model) == (LIT_INPUTS / "two_layer.mlir").read_text()


def test_real_weights_give_the_pytorch_lit_fixture_byte_for_byte():
    """Resources, a splat and written-out values, with the PyTorch resource names."""
    model = _mlp(
        _counting("p_0_weight", 4, 5),
        _init("p_0_bias", np.zeros(4)),
        _counting("p_2_weight", 5, 4),
        _counting("p_2_bias", 5),
        [3, 5],
        4,
        5,
    )
    assert import_onnx(model) == (LIT_INPUTS / "real_weights.mlir").read_text()


# --- each supported op -----------------------------------------------------


def test_matmul_then_add():
    model = _model(
        [
            helper.make_node("MatMul", ["x", "w"], ["m"]),
            helper.make_node("Add", ["m", "b"], ["y"]),
        ],
        [_vi("x", [2, 3])],
        [_vi("y", [2, 4])],
        [_counting("w", 3, 4), _counting("b", 4)],
    )
    text = import_onnx(model)
    _assert_valid_ir(text)
    assert text.startswith(
        "func.func @main(%arg0: tensor<2x3xf32>) -> tensor<2x4xf32> {\n"
        "  %0 = forge.const dense<[[-0.75, -0.625, -0.5, -0.375], "
        "[-0.25, -0.125, 0.0, 0.125], [0.25, 0.375, 0.5, 0.625]]> : tensor<3x4xf32>\n"
        "  %1 = forge.const dense<[-0.25, -0.125, 0.0, 0.125]> : tensor<4xf32>\n"
        "  %2 = forge.matmul %arg0, %0 : (tensor<2x3xf32>, tensor<3x4xf32>) -> tensor<2x4xf32>\n"
        "  %3 = forge.add %2, %1 : (tensor<2x4xf32>, tensor<4xf32>) -> tensor<2x4xf32>\n"
        "  return %3 : tensor<2x4xf32>\n"
        "}\n"
    )


def test_gemm_without_transb_has_no_transpose():
    model = _model(
        [_gemm("x", "w", "b", "y")],
        [_vi("x", [2, 3])],
        [_vi("y", [2, 4])],
        [_counting("w", 3, 4), _counting("b", 4)],
    )
    text = import_onnx(model)
    _assert_valid_ir(text)
    assert (
        "forge.transpose" not in text and "forge.matmul" in text and "forge.add" in text
    )


def test_gemm_without_bias_has_no_add():
    model = _model(
        [_gemm("x", "w", None, "y", transB=1)],
        [_vi("x", [2, 3])],
        [_vi("y", [2, 4])],
        [_counting("w", 4, 3)],
    )
    text = import_onnx(model)
    _assert_valid_ir(text)
    assert "forge.transpose" in text and "forge.add" not in text


@pytest.mark.parametrize("perm", [None, [1, 0]])
def test_transpose_of_a_matrix(perm):
    attrs = {} if perm is None else {"perm": perm}
    model = _model(
        [helper.make_node("Transpose", ["w"], ["y"], **attrs)],
        [_vi("x", [2, 3])],
        [_vi("y", [4, 3])],
        [_counting("w", 3, 4)],
    )
    text = import_onnx(model)
    assert "forge.transpose %0 : (tensor<3x4xf32>) -> tensor<4x3xf32>" in text


def test_relu_only_model_has_no_constants():
    model = _model(
        [helper.make_node("Relu", ["x"], ["y"])], [_vi("x", [4, 4])], [_vi("y", [4, 4])]
    )
    text = import_onnx(model)
    _assert_valid_ir(text)
    assert "forge.const" not in text


def test_identity_is_an_alias_and_emits_nothing():
    """PyTorch writes Identity(a) when two weights are equal and keeps one initializer."""
    model = _model(
        [
            helper.make_node("Identity", ["w"], ["w2"]),
            helper.make_node("MatMul", ["x", "w"], ["m"]),
            helper.make_node("MatMul", ["m", "w2"], ["y"]),
        ],
        [_vi("x", [3, 3])],
        [_vi("y", [3, 3])],
        [_counting("w", 3, 3)],
    )
    text = import_onnx(model)
    _assert_valid_ir(text)
    assert text.count("forge.const") == 1
    assert "forge.matmul %arg0, %0" in text and "forge.matmul %1, %0" in text


def test_identity_can_be_the_output():
    model = _model(
        [helper.make_node("Identity", ["x"], ["y"])],
        [_vi("x", [2, 2])],
        [_vi("y", [2, 2])],
    )
    assert "return %arg0 :" in import_onnx(model)


# --- convolution -----------------------------------------------------------


def _conv(x, w, b, out, **attrs) -> onnx.NodeProto:
    return helper.make_node("Conv", [x, w] + ([b] if b else []), [out], **attrs)


def _conv_model(shape, out_shape, with_bias=True, **attrs) -> onnx.ModelProto:
    inits = [_counting("w", 4, shape[1], 3, 3)] + (
        [_counting("b", 4)] if with_bias else []
    )
    return _model(
        [
            _conv(
                "x", "w", "b" if with_bias else None, "y", kernel_shape=[3, 3], **attrs
            )
        ],
        [_vi("x", list(shape))],
        [_vi("y", list(out_shape))],
        inits,
    )


def test_conv_net_gives_the_pytorch_lit_fixture():
    """Conv, Relu, Conv with padding and a stride: the same text as the PyTorch front end."""
    model = _model(
        [
            _conv(
                "x",
                "p_0_weight",
                "p_0_bias",
                "h",
                kernel_shape=[3, 3],
                pads=[1, 1, 1, 1],
            ),
            helper.make_node("Relu", ["h"], ["r"]),
            _conv(
                "r", "p_2_weight", "p_2_bias", "y", kernel_shape=[3, 3], strides=[2, 2]
            ),
        ],
        [_vi("x", [1, 1, 8, 8])],
        [_vi("y", [1, 2, 3, 3])],
        [
            _counting("p_0_weight", 2, 1, 3, 3),
            _counting("p_0_bias", 2),
            _counting("p_2_weight", 2, 2, 3, 3),
            _counting("p_2_bias", 2),
        ],
    )
    assert import_onnx(model) == (LIT_INPUTS / "conv_net.mlir").read_text()


@pytest.mark.parametrize(
    ("attrs", "out_shape", "emitted"),
    [
        pytest.param(
            {"pads": [1, 2, 1, 2], "strides": [2, 1]},
            (1, 4, 4, 10),
            "{padding = array<i64: 1, 2>, strides = array<i64: 2, 1>}",
            id="stride-and-padding-differ-per-axis",
        ),
        pytest.param(
            {},
            (1, 4, 6, 6),
            "{padding = array<i64: 0, 0>, strides = array<i64: 1, 1>}",
            id="all-defaults",
        ),
        pytest.param(
            {"dilations": [1, 1], "group": 1, "auto_pad": b"NOTSET"},
            (1, 4, 6, 6),
            "{padding = array<i64: 0, 0>, strides = array<i64: 1, 1>}",
            id="explicit-defaults",
        ),
    ],
)
def test_conv_attributes(attrs, out_shape, emitted):
    text = import_onnx(_conv_model((1, 3, 8, 8), out_shape, **attrs))
    _assert_valid_ir(text)
    assert f"forge.conv2d %arg0, %0, %1 {emitted} :" in text


def test_conv_without_bias_has_two_operands():
    text = import_onnx(_conv_model((1, 3, 8, 8), (1, 4, 6, 6), with_bias=False))
    _assert_valid_ir(text)
    assert "forge.conv2d %arg0, %0 {" in text


@pytest.mark.parametrize(
    ("attrs", "match"),
    [
        pytest.param({"dilations": [2, 2]}, "dilations", id="dilations"),
        pytest.param({"group": 2}, "group", id="group"),
        pytest.param({"auto_pad": b"SAME_UPPER"}, "auto_pad", id="auto-pad"),
        pytest.param({"pads": [1, 1, 0, 0]}, "same padding", id="asymmetric-padding"),
    ],
)
def test_conv_variants_that_are_not_supported_are_rejected(attrs, match):
    # the shapes are not checked before the importer says no, so any consistent ones will do
    shape, out = (1, 4, 8, 8), (1, 4, 6, 6)
    model = _model(
        [_conv("x", "w", None, "y", kernel_shape=[3, 3], **attrs)],
        [_vi("x", list(shape))],
        [_vi("y", list(out))],
        [_counting("w", 4, 4, 3, 3)],
    )
    with pytest.raises(UnsupportedOpError, match=match):
        import_onnx(model)


def test_a_1d_convolution_is_rejected():
    model = _model(
        [_conv("x", "w", None, "y", kernel_shape=[3])],
        [_vi("x", [1, 2, 8])],
        [_vi("y", [1, 4, 6])],
        [_counting("w", 4, 2, 3)],
    )
    with pytest.raises(UnsupportedOpError, match="2-D"):
        import_onnx(model)


# --- inputs, outputs, weights ----------------------------------------------


def test_outputs_keep_their_order_and_may_repeat_or_be_the_input():
    model = _model(
        [helper.make_node("Relu", ["x"], ["r"])],
        [_vi("x", [8, 10])],
        [_vi("x", [8, 10]), _vi("r", [8, 10]), _vi("r", [8, 10])],
    )
    text = import_onnx(model)
    assert text == (
        "func.func @main(%arg0: tensor<8x10xf32>) -> "
        "(tensor<8x10xf32>, tensor<8x10xf32>, tensor<8x10xf32>) {\n"
        "  %0 = forge.relu %arg0 : tensor<8x10xf32>\n"
        "  return %arg0, %0, %0 : tensor<8x10xf32>, tensor<8x10xf32>, tensor<8x10xf32>\n"
        "}\n"
    )


def test_an_initializer_also_listed_as_an_input_is_not_an_input():
    """Older ONNX files list every initializer in graph.input as well."""
    model = _model(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        [_vi("x", [2, 3]), _vi("w", [3, 4])],
        [_vi("y", [2, 4])],
        [_counting("w", 3, 4)],
    )
    text = import_onnx(model)
    _assert_valid_ir(text)
    assert text.startswith("func.func @main(%arg0: tensor<2x3xf32>)")


def test_a_model_can_be_read_from_a_file(tmp_path):
    model = _model(
        [helper.make_node("Relu", ["x"], ["y"])], [_vi("x", [2, 2])], [_vi("y", [2, 2])]
    )
    path = tmp_path / "relu.onnx"
    onnx.save(model, path)
    assert import_onnx(path) == import_onnx(str(path)) == import_onnx(model)


def test_resource_names_are_valid_and_unique():
    """ONNX names like 'fc1.weight' are not MLIR identifiers, and 'a.b' / 'a_b' collide."""
    model = _model(
        [
            helper.make_node("MatMul", ["x", "a.b"], ["m"]),
            helper.make_node("MatMul", ["m", "a_b"], ["y"]),
            helper.make_node("Add", ["y", "0bias"], ["z"]),
        ],
        [_vi("x", [2, 5])],
        [_vi("z", [2, 5])],
        [_counting("a.b", 5, 5), _counting("a_b", 5, 5), _counting("0bias", 5)],
    )
    text = import_onnx(model)
    assert "dense_resource<a_b>" in text and "dense_resource<a_b_1>" in text
    assert '      a_b: "0x' in text and '      a_b_1: "0x' in text


# --- fail loudly -----------------------------------------------------------


@pytest.mark.parametrize("op", ["Sigmoid", "Tanh", "Softmax", "Exp"])
def test_unsupported_ops_are_named(op):
    model = _model(
        [helper.make_node(op, ["x"], ["y"])], [_vi("x", [4, 4])], [_vi("y", [4, 4])]
    )
    with pytest.raises(UnsupportedOpError, match=op):
        import_onnx(model)


def test_pooling_is_unsupported_and_named():
    model = _model(
        [helper.make_node("MaxPool", ["x"], ["y"], kernel_shape=[2, 2])],
        [_vi("x", [1, 1, 8, 8])],
        [_vi("y", [1, 1, 7, 7])],
    )
    with pytest.raises(UnsupportedOpError, match="MaxPool"):
        import_onnx(model)


@pytest.mark.parametrize(
    "attrs",
    [{"transA": 1}, {"alpha": 2.0}, {"beta": 0.5}],
    ids=["transA", "alpha", "beta"],
)
def test_gemm_variants_that_are_not_a_plain_linear_are_rejected(attrs):
    model = _model(
        [_gemm("x", "w", "b", "y", **attrs)],
        [_vi("x", [3, 3])],
        [_vi("y", [3, 4])],
        [_counting("w", 3, 4), _counting("b", 4)],
    )
    with pytest.raises(UnsupportedOpError, match="Gemm"):
        import_onnx(model)


def test_gemm_beta_does_not_matter_without_a_bias():
    model = _model(
        [_gemm("x", "w", None, "y", beta=0.5)],
        [_vi("x", [2, 3])],
        [_vi("y", [2, 4])],
        [_counting("w", 3, 4)],
    )
    _assert_valid_ir(import_onnx(model))


@pytest.mark.parametrize(
    ("shape", "perm"),
    [
        pytest.param([2, 3, 4], [0, 2, 1], id="three-dimensional"),
        pytest.param([3, 4], [0, 1], id="identity-permutation-of-a-matrix"),
    ],
)
def test_transpose_of_anything_but_a_matrix_swap_is_rejected(shape, perm):
    model = _model(
        [helper.make_node("Transpose", ["x"], ["y"], perm=perm)],
        [_vi("x", shape)],
        [_vi("y", [shape[i] for i in perm])],
    )
    with pytest.raises(UnsupportedOpError, match="Transpose"):
        import_onnx(model)


def test_matmul_with_a_batched_right_hand_side_is_rejected():
    model = _model(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        [_vi("x", [2, 3, 4])],
        [_vi("y", [2, 3, 5])],
        [_counting("w", 2, 4, 5)],
    )
    with pytest.raises(UnsupportedOpError, match="MatMul"):
        import_onnx(model)


def test_a_dynamic_dimension_is_rejected():
    model = _model(
        [helper.make_node("Relu", ["x"], ["y"])],
        [_vi("x", ["batch", 10])],
        [_vi("y", ["batch", 10])],
    )
    with pytest.raises(UnsupportedOpError, match="dynamic"):
        import_onnx(model)


@pytest.mark.parametrize("elem", [TensorProto.DOUBLE, TensorProto.INT64])
def test_a_dtype_other_than_float32_is_rejected(elem):
    model = _model(
        [helper.make_node("Relu", ["x"], ["y"])],
        [_vi("x", [4, 4], elem)],
        [_vi("y", [4, 4], elem)],
    )
    with pytest.raises(UnsupportedOpError, match="dtype"):
        import_onnx(model)


def test_a_non_float_initializer_is_rejected():
    weight = numpy_helper.from_array(np.zeros((3, 4), dtype=np.float64), "w")
    model = _model(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        [_vi("x", [2, 3])],
        [_vi("y", [2, 4])],
        [weight],
    )
    with pytest.raises(UnsupportedOpError, match="dtype"):
        import_onnx(model)


def test_a_non_finite_weight_is_rejected():
    model = _model(
        [helper.make_node("MatMul", ["x", "w"], ["y"])],
        [_vi("x", [2, 3])],
        [_vi("y", [2, 4])],
        [_init("w", np.full((3, 4), np.nan))],
    )
    with pytest.raises(UnsupportedOpError, match="NaN or infinity"):
        import_onnx(model)


def test_two_inputs_are_rejected():
    model = _model(
        [helper.make_node("Add", ["a", "b"], ["y"])],
        [_vi("a", [2, 2]), _vi("b", [2, 2])],
        [_vi("y", [2, 2])],
    )
    with pytest.raises(UnsupportedOpError, match="exactly one graph input"):
        import_onnx(model)


def test_an_old_opset_is_rejected():
    model = _model(
        [helper.make_node("Relu", ["x"], ["y"])],
        [_vi("x", [2, 2])],
        [_vi("y", [2, 2])],
        opset=10,
    )
    with pytest.raises(UnsupportedOpError, match="opset"):
        import_onnx(model)


def test_a_node_from_another_domain_is_rejected():
    model = _model(
        [helper.make_node("Relu", ["x"], ["y"], domain="com.example")],
        [_vi("x", [2, 2])],
        [_vi("y", [2, 2])],
    )
    model.opset_import.append(helper.make_opsetid("com.example", 1))
    with pytest.raises(UnsupportedOpError, match="com.example"):
        import_onnx(model)
