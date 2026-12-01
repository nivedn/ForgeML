"""Tests for forge_importer.import_module.

Exact-text golden tests pin the canonical models. Everything else is checked
with `_assert_valid_ir`, a small stand-in for the MLIR verifier (forge-opt
checks syntax and types but not shapes until T12) that catches the bug class we hit before: a value declared with
one type and used as another, or a matmul whose shapes do not multiply.
"""

import re
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

import forge_importer
from forge_importer import UnsupportedOpError, import_module

TOY_MLP_IR = """\
func.func @main(%arg0: tensor<8x10xf32>) -> tensor<8x32xf32> {
  %0 = forge.const dense<0.0> : tensor<32x10xf32>
  %1 = forge.const dense<0.0> : tensor<32xf32>
  %2 = forge.transpose %0 : (tensor<32x10xf32>) -> tensor<10x32xf32>
  %3 = forge.matmul %arg0, %2 : (tensor<8x10xf32>, tensor<10x32xf32>) -> tensor<8x32xf32>
  %4 = forge.add %3, %1 : (tensor<8x32xf32>, tensor<32xf32>) -> tensor<8x32xf32>
  %5 = forge.relu %4 : tensor<8x32xf32>
  return %5 : tensor<8x32xf32>
}
"""

TWO_LAYER_IR = """\
func.func @main(%arg0: tensor<8x10xf32>) -> tensor<8x4xf32> {
  %0 = forge.const dense<0.0> : tensor<16x10xf32>
  %1 = forge.const dense<0.0> : tensor<16xf32>
  %2 = forge.const dense<0.0> : tensor<4x16xf32>
  %3 = forge.const dense<0.0> : tensor<4xf32>
  %4 = forge.transpose %0 : (tensor<16x10xf32>) -> tensor<10x16xf32>
  %5 = forge.matmul %arg0, %4 : (tensor<8x10xf32>, tensor<10x16xf32>) -> tensor<8x16xf32>
  %6 = forge.add %5, %1 : (tensor<8x16xf32>, tensor<16xf32>) -> tensor<8x16xf32>
  %7 = forge.relu %6 : tensor<8x16xf32>
  %8 = forge.transpose %2 : (tensor<4x16xf32>) -> tensor<16x4xf32>
  %9 = forge.matmul %7, %8 : (tensor<8x16xf32>, tensor<16x4xf32>) -> tensor<8x4xf32>
  %10 = forge.add %9, %3 : (tensor<8x4xf32>, tensor<4xf32>) -> tensor<8x4xf32>
  return %10 : tensor<8x4xf32>
}
"""

TWO_OUTPUT_IR = """\
func.func @main(%arg0: tensor<8x10xf32>) -> (tensor<8x4xf32>, tensor<8x4xf32>) {
  %0 = forge.const dense<0.0> : tensor<4x10xf32>
  %1 = forge.const dense<0.0> : tensor<4xf32>
  %2 = forge.transpose %0 : (tensor<4x10xf32>) -> tensor<10x4xf32>
  %3 = forge.matmul %arg0, %2 : (tensor<8x10xf32>, tensor<10x4xf32>) -> tensor<8x4xf32>
  %4 = forge.add %3, %1 : (tensor<8x4xf32>, tensor<4xf32>) -> tensor<8x4xf32>
  %5 = forge.relu %4 : tensor<8x4xf32>
  return %5, %4 : tensor<8x4xf32>, tensor<8x4xf32>
}
"""


# --- helpers ---------------------------------------------------------------


def _x(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.randn(*shape).to(dtype)


def _zeroed(model: nn.Module) -> nn.Module:
    """All parameters zero, so golden text does not depend on random initialisation."""
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    return model


def _counting(model: nn.Module) -> nn.Module:
    """Parameter values (i - n/2) / 8 in index order: exact in f32 and easy to read."""
    with torch.no_grad():
        for p in model.parameters():
            n = p.numel()
            p.copy_((torch.arange(n, dtype=torch.float32).reshape(p.shape) - n / 2) / 8)
    return model


def _body(text: str) -> str:
    """The function without the resource trailer that follows it."""
    return text.split("\n{-#")[0]


def _resource_values(text: str, name: str) -> np.ndarray:
    """The f32 values stored under resource `name`, read back from the hex blob."""
    m = re.search(rf'^\s*{name}: "0x([0-9a-f]+)",?$', text, re.MULTILINE)
    assert m, f"no resource named {name}"
    raw = bytes.fromhex(m.group(1))
    assert raw[:4] == (4).to_bytes(4, "little"), "bad alignment header"
    return np.frombuffer(raw[4:], dtype="<f4")


class _Apply(nn.Module):
    """Wraps a function so any single op can be exported as a one-op model."""

    def __init__(self, fn) -> None:
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return self.fn(x)


class _Identity(nn.Module):
    def forward(self, x):
        return x


class _BareMatmul(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.randn(10, 4))

    def forward(self, x):
        return torch.mm(x, self.w)


class _TwoOutputs(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(10, 4)

    def forward(self, x):
        y = self.fc(x)
        return F.relu(y), y


class _SameValueTwice(nn.Module):
    def forward(self, x):
        y = F.relu(x)
        return y, y


class _InputAndResult(nn.Module):
    def forward(self, x):
        return x, F.relu(x)


class _ThreeOutputs(nn.Module):
    """Three results with three different shapes, so a header that repeats one
    type (or reorders them) cannot pass by accident."""

    def __init__(self) -> None:
        super().__init__()
        self.a = nn.Linear(10, 4)
        self.b = nn.Linear(10, 6)

    def forward(self, x):
        return self.a(x), self.b(x), F.relu(x)


class _ReturnsNone(nn.Module):
    def forward(self, x):
        return F.relu(x), None


_TENSOR_TYPE = r"tensor<[^>]*>"


def _dims(tensor_type: str) -> list[int]:
    m = re.fullmatch(r"tensor<((?:\d+x)*)(\w+)>", tensor_type)
    assert m, f"malformed tensor type: {tensor_type!r}"
    return [int(d) for d in m.group(1).split("x") if d]


def _assert_valid_ir(text: str) -> None:
    lines = _body(text).rstrip("\n").splitlines()
    # one result is bare (`-> T`); several are parenthesised (`-> (T1, T2)`)
    results = rf"{_TENSOR_TYPE}|\({_TENSOR_TYPE}(?:, {_TENSOR_TYPE})+\)"
    header = re.fullmatch(
        rf"func\.func @main\(%arg0: ({_TENSOR_TYPE})\) -> ({results}) \{{",
        lines[0],
    )
    assert header, f"bad function header: {lines[0]!r}"
    assert lines[-1] == "}", "function body is not closed"

    types = {"%arg0": header.group(1)}
    return_types = header.group(2).strip("()").split(", ")
    saw_return = False

    def type_of(name: str) -> str:
        assert name in types, f"{name} used before it is defined"
        return types[name]

    for raw in lines[1:-1]:
        line = raw.strip()

        ret = re.fullmatch(
            rf"return (%\w+(?:, %\w+)*) : ({_TENSOR_TYPE}(?:, {_TENSOR_TYPE})*)", line
        )
        if ret:
            names, declared = ret.group(1).split(", "), ret.group(2).split(", ")
            assert [type_of(n) for n in names] == declared, (
                f"returned values disagree with their definitions: {line!r}"
            )
            assert declared == return_types, (
                f"return types {declared} do not match the header's {return_types}"
            )
            saw_return = True
            continue

        m = re.fullmatch(r"(%\w+) = forge\.(\w+) (.+)", line)
        assert m, f"unparseable line: {line!r}"
        name, op, rest = m.groups()
        assert name not in types, f"{name} is defined twice"

        if op == "const":
            c = re.fullmatch(
                rf"(?:dense<[^>]*>|dense_resource<\w+>) : ({_TENSOR_TYPE})", rest
            )
            assert c, f"bad const: {line!r}"
            types[name] = c.group(1)
        elif op in ("transpose", "matmul"):
            s = re.fullmatch(rf"(.+?) : \((.+?)\) -> ({_TENSOR_TYPE})", rest)
            assert s, f"bad {op}: {line!r}"
            operands = s.group(1).split(", ")
            in_types = s.group(2).split(", ")
            out_type = s.group(3)
            assert [type_of(o) for o in operands] == in_types, (
                f"operand types disagree with their definitions: {line!r}"
            )
            if op == "transpose":
                assert len(operands) == 1
                assert _dims(in_types[0])[::-1] == _dims(out_type)
            else:
                assert len(operands) == 2
                lhs, rhs, out = map(_dims, (in_types[0], in_types[1], out_type))
                assert lhs[-1] == rhs[-2], f"inner dims do not agree: {line!r}"
                assert out == lhs[:-1] + [rhs[-1]], f"bad result shape: {line!r}"
            types[name] = out_type
        elif op == "add":
            a = re.fullmatch(
                rf"(%\w+), (%\w+) : \(({_TENSOR_TYPE}), ({_TENSOR_TYPE})\) -> ({_TENSOR_TYPE})",
                rest,
            )
            assert a, f"bad add: {line!r}"
            lhs_name, rhs_name, lhs_type, rhs_type, result = a.groups()
            assert [type_of(lhs_name), type_of(rhs_name)] == [lhs_type, rhs_type], (
                f"operand types disagree with their definitions: {line!r}"
            )
            assert lhs_type == result
            rhs_dims, result_dims = _dims(rhs_type), _dims(result)
            assert result_dims[len(result_dims) - len(rhs_dims) :] == rhs_dims, (
                f"add operand is not broadcast-compatible: {line!r}"
            )
            types[name] = result
        elif op == "conv2d":
            c = re.fullmatch(
                rf"(%\w+), (%\w+)(?:, (%\w+))? "
                r"\{padding = array<i64: (\d+), (\d+)>, strides = array<i64: (\d+), (\d+)>\} "
                rf": \((.+?)\) -> ({_TENSOR_TYPE})",
                rest,
            )
            assert c, f"bad conv2d: {line!r}"
            *operands, ph, pw, sh, sw = c.groups()[:7]
            in_types = c.group(8).split(", ")
            out_type = c.group(9)
            names = [n for n in operands if n]
            assert [type_of(n) for n in names] == in_types, (
                f"operand types disagree with their definitions: {line!r}"
            )
            x, w, o = _dims(in_types[0]), _dims(in_types[1]), _dims(out_type)
            assert len(x) == len(w) == 4 and x[1] == w[1], (
                f"bad conv2d operands: {line!r}"
            )
            if len(in_types) == 3:
                assert _dims(in_types[2]) == [w[0]], f"bad conv2d bias: {line!r}"
            h = (x[2] + 2 * int(ph) - w[2]) // int(sh) + 1
            wd = (x[3] + 2 * int(pw) - w[3]) // int(sw) + 1
            assert o == [x[0], w[0], h, wd], f"bad conv2d result shape: {line!r}"
            types[name] = out_type
        elif op == "relu":
            r = re.fullmatch(rf"(%\w+) : ({_TENSOR_TYPE})", rest)
            assert r, f"bad relu: {line!r}"
            assert type_of(r.group(1)) == r.group(2)
            types[name] = r.group(2)
        else:
            pytest.fail(f"unknown forge op: {op}")

    assert saw_return, "function never returns"


# --- golden output ---------------------------------------------------------


def test_single_linear_relu_matches_golden_output():
    model = _zeroed(nn.Sequential(nn.Linear(10, 32), nn.ReLU()))
    assert import_module(model, _x(8, 10)) == TOY_MLP_IR


def test_two_layer_mlp_matches_golden_output():
    model = _zeroed(nn.Sequential(nn.Linear(10, 16), nn.ReLU(), nn.Linear(16, 4)))
    assert import_module(model, _x(8, 10)) == TWO_LAYER_IR


# --- supported ops: structure holds across shapes --------------------------


@pytest.mark.parametrize(
    ("input_shape", "out_features"),
    [
        pytest.param((1, 10), 32, id="batch-of-one"),
        pytest.param((8, 10), 32, id="wide"),
        pytest.param((8, 32), 10, id="narrow"),
        pytest.param((8, 10), 10, id="square-weight"),
        pytest.param((3, 1), 1, id="1x1"),
        pytest.param((2, 8, 10), 4, id="3d-input"),
    ],
)
def test_linear_is_well_formed_for_any_shape(input_shape, out_features):
    model = nn.Linear(input_shape[-1], out_features)
    text = import_module(model, _x(*input_shape))
    _assert_valid_ir(text)
    # aten.linear always means x @ W^T, even when W happens to be square
    assert "forge.transpose" in text


def test_linear_without_relu_returns_the_bias_add():
    text = import_module(nn.Linear(10, 4), _x(8, 10))
    _assert_valid_ir(text)
    assert "forge.relu" not in text
    op_before_return = _body(text).strip().splitlines()[-3]
    assert "forge.add" in op_before_return


def test_relu_only_model_has_no_constants():
    text = import_module(_Apply(F.relu), _x(4, 4))
    _assert_valid_ir(text)
    assert "forge.const" not in text


def test_identity_model_returns_the_argument():
    text = import_module(_Identity(), _x(8, 10))
    _assert_valid_ir(text)
    assert "return %arg0" in text


def test_bare_matmul_is_not_transposed():
    text = import_module(_BareMatmul(), _x(8, 10))
    _assert_valid_ir(text)
    assert "forge.transpose" not in text


def test_add_of_input_with_itself():
    text = import_module(_Apply(lambda t: t + t), _x(8, 10))
    _assert_valid_ir(text)
    assert "forge.add %arg0, %arg0" in text


# --- multiple outputs ------------------------------------------------------


def test_two_outputs_match_golden_output():
    assert import_module(_zeroed(_TwoOutputs()), _x(8, 10)) == TWO_OUTPUT_IR


@pytest.mark.parametrize(
    ("make_model", "n_outputs"),
    [
        pytest.param(_TwoOutputs, 2, id="result-and-intermediate"),
        pytest.param(_SameValueTwice, 2, id="same-value-twice"),
        pytest.param(_InputAndResult, 2, id="input-and-result"),
        pytest.param(_ThreeOutputs, 3, id="three-different-shapes"),
    ],
)
def test_every_output_is_returned_and_declared(make_model, n_outputs):
    text = import_module(make_model(), _x(8, 10))
    _assert_valid_ir(text)

    lines = _body(text).splitlines()
    declared = re.search(r"-> (.*) \{$", lines[0]).group(1)
    returned = lines[-2].removeprefix("return ").split(" : ")[0].split(", ")
    assert declared.count("tensor<") == n_outputs, "header lists the wrong result count"
    assert len(returned) == n_outputs, "return carries the wrong value count"


def test_outputs_keep_the_order_of_the_return_statement():
    text = import_module(_ThreeOutputs(), _x(8, 10))
    header = text.splitlines()[0]
    assert header.endswith(
        "-> (tensor<8x4xf32>, tensor<8x6xf32>, tensor<8x10xf32>) {"
    ), header


def test_non_tensor_output_is_rejected():
    """`return relu(x), None` leaves None in the output tuple. It has no .meta,
    so it must raise UnsupportedOpError, not a raw AttributeError."""
    with pytest.raises(UnsupportedOpError):
        import_module(_ReturnsNone(), _x(8, 10))


# --- fail loudly -----------------------------------------------------------


@pytest.mark.parametrize(
    ("make_model", "input_shape", "op_name"),
    [
        pytest.param(lambda: _Apply(torch.sigmoid), (8, 10), "sigmoid", id="sigmoid"),
        pytest.param(lambda: _Apply(torch.tanh), (8, 10), "tanh", id="tanh"),
        pytest.param(lambda: _Apply(F.gelu), (8, 10), "gelu", id="gelu"),
        pytest.param(
            lambda: _Apply(lambda t: F.softmax(t, dim=-1)),
            (8, 10),
            "softmax",
            id="softmax",
        ),
        pytest.param(
            lambda: nn.MaxPool2d(2), (1, 1, 8, 8), "max_pool2d", id="max-pool"
        ),
        pytest.param(
            lambda: nn.Conv2d(1, 2, 3, dilation=2),
            (1, 1, 8, 8),
            "dilation",
            id="dilation",
        ),
        pytest.param(
            lambda: nn.Conv2d(2, 4, 3, groups=2), (1, 2, 8, 8), "groups", id="groups"
        ),
        pytest.param(
            lambda: nn.Conv2d(1, 2, 3, padding="same"),
            (1, 1, 8, 8),
            r"aten\.conv2d\.padding",
            id="padding-same",
        ),
        pytest.param(lambda: nn.Conv1d(1, 2, 3), (1, 1, 8), "conv1d", id="conv1d"),
    ],
)
def test_unsupported_op_raises_and_names_the_op(make_model, input_shape, op_name):
    with pytest.raises(UnsupportedOpError, match=op_name):
        import_module(make_model(), _x(*input_shape))


def test_unsupported_op_error_message_names_the_full_overload():
    with pytest.raises(UnsupportedOpError, match=r"aten\.sigmoid\.default"):
        import_module(_Apply(torch.sigmoid), _x(8, 10))


def test_unsupported_op_error_is_a_not_implemented_error():
    assert issubclass(UnsupportedOpError, NotImplementedError)


@pytest.mark.parametrize(
    "dtype", [torch.float64, torch.float16, torch.bfloat16, torch.int64]
)
def test_unsupported_input_dtype_raises(dtype):
    with pytest.raises(UnsupportedOpError, match="dtype"):
        import_module(_Identity(), _x(8, 10, dtype=dtype))


def test_unsupported_parameter_dtype_raises():
    model = nn.Linear(10, 4).double()
    with pytest.raises(UnsupportedOpError, match="dtype"):
        import_module(model, _x(8, 10, dtype=torch.float64))


# --- known gaps: these fail until the importer is fixed --------------------


def test_linear_without_bias_never_crashes_unexpectedly():
    """bias=False gives aten.linear two args, not three. Either supporting it
    or raising UnsupportedOpError is fine; a raw IndexError is not."""
    model = nn.Linear(10, 4, bias=False)
    try:
        text = import_module(model, _x(8, 10))
    except UnsupportedOpError:
        return
    _assert_valid_ir(text)
    assert "forge.matmul" in text
    assert "forge.add" not in text


# --- importer hygiene ------------------------------------------------------


def test_public_api():
    assert {"import_module", "UnsupportedOpError"} <= set(forge_importer.__all__)


def test_repeated_imports_of_the_same_model_are_identical():
    model = nn.Sequential(nn.Linear(10, 32), nn.ReLU())
    assert import_module(model, _x(8, 10)) == import_module(model, _x(8, 10))


def test_output_depends_on_input_shape_not_input_values():
    model = nn.Sequential(nn.Linear(10, 32), nn.ReLU())
    assert import_module(model, torch.zeros(8, 10)) == import_module(
        model, torch.randn(8, 10) * 1000
    )


# --- convolution -----------------------------------------------------------

CONV_IR = """\
func.func @main(%arg0: tensor<1x1x4x4xf32>) -> tensor<1x2x2x2xf32> {
  %0 = forge.const dense<0.0> : tensor<2x1x3x3xf32>
  %1 = forge.const dense<0.0> : tensor<2xf32>
  %2 = forge.conv2d %arg0, %0, %1 {padding = array<i64: 0, 0>, strides = array<i64: 1, 1>} : (tensor<1x1x4x4xf32>, tensor<2x1x3x3xf32>, tensor<2xf32>) -> tensor<1x2x2x2xf32>
  return %2 : tensor<1x2x2x2xf32>
}
"""


def test_conv2d_matches_golden_output():
    assert import_module(_zeroed(nn.Conv2d(1, 2, 3)), _x(1, 1, 4, 4)) == CONV_IR


@pytest.mark.parametrize(
    ("kwargs", "in_shape", "attrs", "result"),
    [
        pytest.param(
            {"padding": 1},
            (1, 3, 8, 8),
            "{padding = array<i64: 1, 1>, strides = array<i64: 1, 1>}",
            "tensor<1x4x8x8xf32>",
            id="padding-keeps-the-size",
        ),
        pytest.param(
            {"stride": 2, "padding": 1},
            (2, 3, 8, 8),
            "{padding = array<i64: 1, 1>, strides = array<i64: 2, 2>}",
            "tensor<2x4x4x4xf32>",
            id="stride-and-padding",
        ),
        pytest.param(
            {"stride": (2, 1), "padding": (1, 0)},
            (1, 3, 9, 7),
            "{padding = array<i64: 1, 0>, strides = array<i64: 2, 1>}",
            "tensor<1x4x5x5xf32>",
            id="different-per-axis",
        ),
        pytest.param(
            {"stride": 3},
            (1, 3, 8, 8),
            "{padding = array<i64: 0, 0>, strides = array<i64: 3, 3>}",
            "tensor<1x4x2x2xf32>",
            id="stride-rounds-down",
        ),
    ],
)
def test_conv2d_attributes_and_shapes(kwargs, in_shape, attrs, result):
    text = import_module(_counting(nn.Conv2d(3, 4, 3, **kwargs)), _x(*in_shape))
    _assert_valid_ir(text)
    assert f"forge.conv2d %arg0, %0, %1 {attrs} :" in text
    assert text.count(result) >= 2  # the result type and the function's


def test_conv2d_without_bias_has_two_operands():
    text = import_module(_counting(nn.Conv2d(3, 4, 3, bias=False)), _x(1, 3, 8, 8))
    _assert_valid_ir(text)
    assert "forge.conv2d %arg0, %0 {" in text
    assert text.count("forge.const") == 1


def test_conv_relu_conv_chain():
    model = nn.Sequential(
        nn.Conv2d(1, 2, 3, padding=1), nn.ReLU(), nn.Conv2d(2, 2, 3, stride=2)
    )
    text = import_module(model, _x(1, 1, 8, 8))
    _assert_valid_ir(text)
    assert text.count("forge.conv2d") == 2 and "forge.relu" in text
    assert "-> tensor<1x2x3x3xf32>" in text.splitlines()[0]


# --- real weights ----------------------------------------------------------


def _real_weights_model() -> nn.Module:
    """One of each kind of constant: two resources (the 20-value weights), a splat (the first
    bias is zero) and values written out (the second bias)."""
    model = _counting(nn.Sequential(nn.Linear(5, 4), nn.ReLU(), nn.Linear(4, 5)))
    with torch.no_grad():
        model[0].bias.zero_()
    return model


def _conv_net_model() -> nn.Module:
    """Conv, ReLU, conv with a stride: real weights, no pooling or flattening needed."""
    model = nn.Sequential(
        nn.Conv2d(1, 2, 3, padding=1), nn.ReLU(), nn.Conv2d(2, 2, 3, stride=2)
    )
    return _counting(model)


def _ragged_mlp_model() -> nn.Module:
    """Sizes that no tile divides (40 rows in tiles of 16), with real weights."""
    return _counting(nn.Sequential(nn.Linear(40, 48), nn.ReLU(), nn.Linear(48, 20)))


def test_small_weights_are_written_out():
    text = import_module(_counting(nn.Linear(3, 2)), _x(1, 3))
    assert (
        "forge.const dense<[[-0.375, -0.25, -0.125], [0.0, 0.125, 0.25]]> : tensor<2x3xf32>"
        in text
    )
    assert "forge.const dense<[-0.125, 0.0]> : tensor<2xf32>" in text
    assert "dialect_resources" not in text


def test_equal_elements_become_a_splat_however_large():
    model = nn.Linear(40, 30)
    with torch.no_grad():
        model.weight.fill_(1.5)
        model.bias.zero_()
    text = import_module(model, _x(2, 40))
    assert "forge.const dense<1.5> : tensor<30x40xf32>" in text
    assert "forge.const dense<0.0> : tensor<30xf32>" in text
    assert "dialect_resources" not in text


def test_large_weights_become_a_resource_with_the_exact_bytes():
    model = _counting(nn.Linear(5, 4))
    text = import_module(model, _x(2, 5))
    assert "forge.const dense_resource<p_weight> : tensor<4x5xf32>" in text
    assert text.rstrip().endswith("#-}")
    assert np.array_equal(
        _resource_values(text, "p_weight"), model.weight.detach().numpy().ravel()
    )


def test_sixteen_elements_are_written_out_and_seventeen_become_a_resource():
    sixteen = import_module(_counting(nn.Linear(4, 4)), _x(1, 4))
    assert "forge.const dense<[[" in sixteen and "dialect_resources" not in sixteen
    seventeen = import_module(_counting(nn.Linear(17, 1)), _x(1, 17))
    assert "forge.const dense_resource<p_weight> : tensor<1x17xf32>" in seventeen


def test_several_resources_are_separated_by_commas():
    """MLIR needs a comma between resource entries. One entry alone would hide a missing one,
    and a model with a large weight and a large bias has two."""
    text = import_module(_counting(nn.Linear(20, 20)), _x(1, 20))
    assert '",\n      p_bias: "0x' in text
    assert text.count('"0x') == 2 and text.rstrip().endswith("#-}")


def test_a_big_tensor_is_imported_exactly():
    torch.manual_seed(0)
    model = nn.Linear(512, 512)  # 262144 weights
    text = import_module(model, _x(2, 512))
    assert np.array_equal(
        _resource_values(text, "p_weight"), model.weight.detach().numpy().ravel()
    )


def test_negative_zero_is_not_mistaken_for_a_splat():
    model = nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[-0.0, 0.0]]))
        model.bias.zero_()
    assert "forge.const dense<[[-0.0, 0.0]]> : tensor<1x2xf32>" in import_module(
        model, _x(1, 2)
    )


def test_tiny_and_huge_numbers_keep_a_decimal_point():
    model = nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1e-5, 3e38]]))
        model.bias.zero_()
    assert "dense<[[1.0e-05, 3.0e+38]]>" in import_module(model, _x(1, 2))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_weights_are_rejected(bad):
    model = nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, bad]]))
    with pytest.raises(UnsupportedOpError, match="NaN or infinity"):
        import_module(model, _x(1, 2))


def test_buffers_and_constants_carry_their_values():
    class AddBoth(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("b", torch.tensor([1.0, 2.0, 3.0, 4.0]))
            self.c = torch.tensor([5.0, 6.0, 7.0, 8.0])

        def forward(self, x):
            return x + self.b + self.c

    text = import_module(AddBoth(), _x(3, 4))
    _assert_valid_ir(text)
    assert "forge.const dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32>" in text
    assert "forge.const dense<[5.0, 6.0, 7.0, 8.0]> : tensor<4xf32>" in text


# --- lit fixtures ----------------------------------------------------------

# test/Forge/Inputs holds importer output that the lit tests feed to forge-opt.
# If the importer changes, this fails until the files are regenerated.
LIT_INPUTS = Path(__file__).resolve().parents[2] / "test" / "Forge" / "Inputs"


@pytest.mark.parametrize(
    ("name", "make_model"),
    [
        pytest.param(
            "two_layer.mlir",
            lambda: _zeroed(
                nn.Sequential(nn.Linear(10, 16), nn.ReLU(), nn.Linear(16, 4))
            ),
            id="two-layer",
        ),
        pytest.param(
            "two_output.mlir", lambda: _zeroed(_TwoOutputs()), id="two-output"
        ),
        pytest.param("input_and_result.mlir", _InputAndResult, id="input-and-result"),
        pytest.param("same_value_twice.mlir", _SameValueTwice, id="same-value-twice"),
        pytest.param(
            "real_weights.mlir", lambda: _real_weights_model(), id="real-weights"
        ),
        pytest.param("conv_net.mlir", lambda: _conv_net_model(), id="conv-net"),
        pytest.param("ragged_mlp.mlir", lambda: _ragged_mlp_model(), id="ragged-mlp"),
    ],
)
def test_lit_input_matches_importer_output(name, make_model):
    shapes = {
        "real_weights.mlir": (3, 5),
        "conv_net.mlir": (1, 1, 8, 8),
        "ragged_mlp.mlir": (40, 40),
    }
    x = _x(*shapes.get(name, (8, 10)))
    assert import_module(make_model(), x) == (LIT_INPUTS / name).read_text()
