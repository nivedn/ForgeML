"""INT8 in the forge dialect (T80): the three ops, the weight-quantizing pass, calibration.

The compiled program runs on the CPU (the lowering to linalg and LLVM). The runner prints floats
with six digits, so a float result is compared to numpy to that precision; the integers are
checked exactly by dequantizing with a scale of 1, which is exact for |q| < 2**24.
"""

import re
import subprocess
from itertools import pairwise

import numpy as np
import pytest
import torch
from torch import nn

from forge_importer import execute, import_module
from forge_importer import quantize as Q

pytestmark = pytest.mark.skipif(
    not execute.AVAILABLE, reason="needs `just build` and LLVM"
)


def run_forge(
    body: str, x: np.ndarray, out: tuple[int, ...] | None = None
) -> np.ndarray:
    """`@main(%x)` with `body` (forge ops), lowered to the CPU and run on x."""
    shape = "x".join(map(str, x.shape))
    result = "x".join(map(str, out or x.shape))
    text = f"func.func @main(%x: tensor<{shape}xf32>) -> tensor<{result}xf32> {{\n{body}\n}}\n"
    return execute.execute(execute.forge_opt(text, "--convert-forge-to-linalg"), x)[0]


# ---------------------------------------------------------------- the ops, against numpy


def test_quantize_rounds_half_to_even_clamps_and_matches_numpy_exactly():
    # ties (0.5, 1.5, 2.5, negatives too), the clamp at +-127, a value just under a tie
    x = np.array([[0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 1000.0, -1000.0, 126.5, 127.5, 0.49999997, 3.7]], np.float32)  # fmt: skip
    got = run_forge(
        "  %q = forge.quantize %x {scale = [1.0 : f32]} : (tensor<1x12xf32>) -> tensor<1x12xi8>\n"
        "  %d = forge.dequantize %q {scale = [1.0 : f32]} : (tensor<1x12xi8>) -> tensor<1x12xf32>\n"
        "  return %d : tensor<1x12xf32>",
        x,
    )
    want = Q.dequantize_np(Q.quantize_np(x, 1.0), 1.0)
    assert np.array_equal(got, want)
    assert got.tolist() == [[0, 2, 2, 0, -2, -2, 127, -127, 126, 127, 0, 4]]
    assert got.min() == -127  # never -128


def test_a_scale_other_than_one_and_per_channel_scales_match_numpy():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 3, (4, 6)).astype(np.float32)
    got = run_forge(
        "  %q = forge.quantize %x {scale = [0.07 : f32]} : (tensor<4x6xf32>) -> tensor<4x6xi8>\n"
        "  %d = forge.dequantize %q {scale = [0.07 : f32]} : (tensor<4x6xi8>) -> tensor<4x6xf32>\n"
        "  return %d : tensor<4x6xf32>",
        x,
    )
    s = np.float32(0.07)
    np.testing.assert_allclose(got, Q.dequantize_np(Q.quantize_np(x, s), s), rtol=2e-6)
    scales = np.array([0.5, 1.0, 2.0, 0.25], np.float32)
    text = ", ".join(f"{v} : f32" for v in scales)
    got = run_forge(
        f"  %q = forge.quantize %x {{scale = [{text}], axis = 0 : i64}} : (tensor<4x6xf32>) -> tensor<4x6xi8>\n"
        f"  %d = forge.dequantize %q {{scale = [{text}], axis = 0 : i64}} : (tensor<4x6xi8>) -> tensor<4x6xf32>\n"
        "  return %d : tensor<4x6xf32>",
        x,
    )
    np.testing.assert_allclose(
        got, Q.dequantize_np(Q.quantize_np(x, scales, 0), scales, 0), rtol=2e-6
    )


def test_qmatmul_is_the_exact_integer_product():
    """x -> quantize (scale 1) -> qmatmul with an int8 constant -> dequantize (scale 1): the whole
    pipeline in integers, so the result must equal numpy's int32 matmul to the bit. The values are
    chosen to put the products near the ends of the int8 range."""
    rng = np.random.default_rng(1)
    x = rng.integers(-127, 128, (5, 40)).astype(np.float32)
    w = rng.integers(-127, 128, (40, 7)).astype(np.int8)
    w[0, 0], w[1, 0], x[0, 0], x[0, 1] = 127, -127, 127, 127
    blob = "0x" + w.tobytes().hex()
    got = run_forge(
        "  %q = forge.quantize %x {scale = [1.0 : f32]} : (tensor<5x40xf32>) -> tensor<5x40xi8>\n"
        f'  %w = forge.const dense<"{blob}"> : tensor<40x7xi8>\n'
        "  %acc = forge.qmatmul %q, %w : (tensor<5x40xi8>, tensor<40x7xi8>) -> tensor<5x7xi32>\n"
        "  %d = forge.dequantize %acc {scale = [1.0 : f32]} : (tensor<5x7xi32>) -> tensor<5x7xf32>\n"
        "  return %d : tensor<5x7xf32>",
        x,
        out=(5, 7),
    )  # fmt: skip
    assert got.shape == (5, 7)
    want = Q.qmatmul_np(x.astype(np.int8), w).astype(np.float32)
    assert np.array_equal(got, want)


# ---------------------------------------------------------------- the pass


def parse_i8(attr: str) -> np.ndarray:
    """The int8 values of a printed dense attribute: a hex blob, or nested lists of numbers."""
    if attr.startswith('"0x'):
        return np.frombuffer(bytes.fromhex(attr[3:-1]), dtype=np.int8)
    return np.array([int(v) for v in re.findall(r"-?\d+", attr)], dtype=np.int8)


def mlp(seed=0, dims=(16, 12, 5)):
    torch.manual_seed(seed)
    layers = []
    for i, (k, n) in enumerate(pairwise(dims)):
        layers.append(nn.Linear(k, n))
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers).eval()


def parts(model: nn.Module):
    linears = [m for m in model if isinstance(m, nn.Linear)]
    relus = [isinstance(model[i + 1], nn.ReLU) if i + 1 < len(model) else False for i, m in enumerate(model) if isinstance(m, nn.Linear)]  # fmt: skip
    return [
        (m.weight.detach().numpy(), m.bias.detach().numpy(), r)
        for m, r in zip(linears, relus, strict=True)
    ]


@pytest.mark.parametrize("dims", [(16, 12, 5), (9, 20, 20, 3), (33, 7), (6, 1)])
def test_a_quantized_mlp_gives_the_numpy_reference_and_stays_near_pytorch(dims):
    model = mlp(dims=dims)
    x = torch.randn(7, dims[0])
    # calibrated on samples that include x: an input beyond the calibrated range is clipped, and
    # the test is about the arithmetic, not about calibration
    scales = Q.calibrate(model, [torch.randn(32, dims[0]) for _ in range(4)] + [x])
    program = Q.quantize(import_module(model, x), scales)
    got = execute.execute(
        execute.forge_opt(program, "--convert-forge-to-linalg"), x.numpy()
    )[0]
    ref = Q.reference_mlp(parts(model), x.numpy(), scales)
    np.testing.assert_allclose(
        got, ref, rtol=5e-6, atol=1e-6
    )  # the runner prints six digits
    want = model(x).detach().numpy()
    # int8 is not exact: within a few per cent of the output's range, and not nothing
    err = np.abs(got - want).max()
    assert err < 0.05 * np.abs(want).max()
    assert err > 0


def test_the_weights_and_scales_the_pass_writes_are_the_numpy_ones_bit_for_bit():
    model = mlp(dims=(16, 12, 5))
    scales = Q.calibrate(model, [torch.randn(32, 16)])
    text = Q.quantize(import_module(model, torch.randn(3, 16)), scales)
    consts = [
        (arr, k, n)
        for arr, k, n in (
            (parse_i8(m.group(1)), *map(int, m.group(2, 3)))
            for m in re.finditer(
                r"forge\.const dense<(.*?)> : tensor<(\d+)x(\d+)xi8>", text
            )
        )
    ]
    dequants = re.findall(r"forge\.dequantize .*?scale = \[([^\]]*)\]", text)
    assert len(consts) == 2 == len(dequants)
    for (got, k, n), deq, (w, _, _), sx in zip(consts, dequants, parts(model), scales, strict=True):  # fmt: skip
        wt = w.T
        sw = Q.weight_scales(wt)
        want = Q.quantize_np(wt, sw, axis=1)
        got = got.reshape(k, n)
        assert np.array_equal(got, want)
        printed = np.array([float(v.split(":")[0]) for v in deq.split(",")], np.float32)
        assert np.array_equal(printed, np.float32(sx) * sw)


def test_per_channel_weights_are_better_than_one_scale_for_the_whole_matrix():
    """A weight whose channels differ by 100x in size: one scale wastes the small channels."""
    rng = np.random.default_rng(0)
    w = rng.normal(0, 1, (64, 8)).astype(np.float32) * np.array([100, 1, 1, 1, 1, 1, 1, 0.01], np.float32)  # fmt: skip
    per_channel = Q.dequantize_np(
        Q.quantize_np(w, Q.weight_scales(w), 1), Q.weight_scales(w), 1
    )
    one = np.float32(np.abs(w).max() / 127)
    per_tensor = Q.dequantize_np(Q.quantize_np(w, one), one)
    rel = lambda a: np.abs(a - w).max(axis=0) / np.abs(w).max(axis=0)
    assert (rel(per_channel) <= rel(per_tensor)).all()
    assert (
        rel(per_tensor)[-1] > 10 * rel(per_channel)[-1]
    )  # the 0.01 channel is lost entirely
    # and per channel, the error is half a step of that channel at most
    assert (np.abs(per_channel - w) <= Q.weight_scales(w) / 2 * 1.0001).all()


def test_a_convolution_is_quantized_too_and_stays_near_pytorch():
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(2, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 3, 3)
    ).eval()
    batches = [torch.randn(1, 2, 8, 8) for _ in range(4)]
    scales = Q.calibrate(model, batches)
    assert len(scales) == 2
    x = torch.randn(1, 2, 8, 8)
    program = Q.quantize(import_module(model, x), scales)
    assert program.count("forge.qmatmul") == 2 and "forge.linear" not in program
    got = execute.execute(
        execute.forge_opt(program, "--convert-forge-to-linalg"), x.numpy()
    )[0]
    want = model(x).detach().numpy()
    assert np.abs(got - want).max() < 0.05 * np.abs(want).max()


def test_calibration_takes_the_largest_value_over_all_batches_in_call_order():
    model = mlp(dims=(4, 3, 2))
    small, big = torch.full((2, 4), 0.5), torch.full((2, 4), -3.0)
    first = Q.calibrate(model, [small, big])[0]
    assert first == pytest.approx(3.0 / 127, rel=1e-6)
    assert Q.calibrate(model, [small])[0] == pytest.approx(0.5 / 127, rel=1e-6)
    zeros = Q.calibrate(model, [torch.zeros(2, 4)])
    assert zeros[0] == 1.0  # an all-zero input has no scale to speak of
    assert len(Q.calibrate(model, [small])) == 2  # one per Linear


# ---------------------------------------------------------------- what the pass refuses


def test_the_pass_needs_one_scale_per_op_and_a_positive_one():
    text = import_module(mlp(dims=(4, 3, 2)), torch.randn(1, 4))
    flags = ["--forge-im2col", "--forge-fuse"]

    def fails(option: str) -> str:
        r = subprocess.run(
            [str(execute.FORGE_OPT), *flags, f"--forge-quantize={option}", "--mlir-print-op-on-diagnostic=false"],
            input=text, capture_output=True, text=True, check=False,
        )  # fmt: skip
        assert r.returncode != 0
        return r.stderr

    assert "needs one activation scale for each of the 2 ops" in fails("act-scales=0.1")
    assert "got 0" in fails("act-scales=")
    assert "greater than zero, got 0" in fails("act-scales=0.1,0")
    assert "greater than zero, got -1" in fails("act-scales=-1,0.1")


def test_a_matmul_of_two_activations_is_left_in_float():
    text = (
        "func.func @main(%a: tensor<2x3xf32>, %b: tensor<3x2xf32>) -> tensor<2x2xf32> {\n"
        "  %c = forge.matmul %a, %b : (tensor<2x3xf32>, tensor<3x2xf32>) -> tensor<2x2xf32>\n"
        "  return %c : tensor<2x2xf32>\n}\n"
    )
    out = execute.forge_opt(text, "--forge-quantize=act-scales=")
    assert "forge.matmul" in out and "forge.quantize" not in out
