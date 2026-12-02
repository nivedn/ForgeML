"""T46: the fused linear + bias + relu kernel against what eager PyTorch does."""

import pytest
import torch

pytest.importorskip("triton")
from kernels import device
from kernels.fused_linear import (
    FusedLinear,
    configs,
    fused_linear,
    fused_linear_splitk,
    reference,
)

try:
    DEVICE = device()
except RuntimeError:
    pytest.skip("no GPU", allow_module_level=True)

FIXED = (
    32,
    32,
    32,
)  # a tile that needs no autotuning, for the tests that are not about it


def data(m, n, k, dtype=torch.float32, bias=True):
    g = torch.Generator(device="cpu").manual_seed(m * 1000 + n * 10 + k)
    x = torch.randn(m, k, generator=g).to(DEVICE, dtype)
    w = (torch.randn(n, k, generator=g) / k**0.5).to(DEVICE, dtype)
    b = torch.randn(n, generator=g).to(DEVICE, dtype) if bias else None
    return x, w, b


@pytest.mark.parametrize(
    "shape", [(32, 32, 32), (33, 17, 65), (100, 70, 90), (1, 40, 7), (5, 1, 33)]
)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("relu", [True, False])
def test_it_equals_eager_on_shapes_that_do_not_divide_the_tile(shape, bias, relu):
    x, w, b = data(*shape, bias=bias)
    torch.testing.assert_close(
        fused_linear(x, w, b, relu, config=FIXED),
        reference(x, w, b, relu),
        rtol=1e-4,
        atol=1e-4,
    )


def test_the_bias_is_added_once_not_once_per_k_step():
    """K spans four steps of the loop. A bias added inside it would be four times too big."""
    x, w, b = data(8, 16, 128)
    zero = torch.zeros_like(x)
    out = fused_linear(zero, w, b, relu=False, config=FIXED)
    torch.testing.assert_close(out, b.expand_as(out))


def test_the_relu_clamps_negatives_and_keeps_positives():
    x, w, b = data(64, 48, 40)
    out = fused_linear(x, w, b, relu=True, config=FIXED)
    plain = fused_linear(x, w, b, relu=False, config=FIXED)
    assert (out >= 0).all() and (plain < 0).any()
    torch.testing.assert_close(out, plain.clamp(min=0))


def test_leading_dimensions_are_folded_into_the_rows():
    x = torch.randn(3, 5, 24, device=DEVICE)
    w = torch.randn(10, 24, device=DEVICE)
    out = fused_linear(x, w, None, relu=False, config=FIXED)
    assert out.shape == (3, 5, 10)
    torch.testing.assert_close(
        out, torch.nn.functional.linear(x, w), rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize(
    "config", [(16, 32, 32), (32, 64, 32), (64, 64, 32), (64, 128, 32)]
)
def test_every_tile_shape_gives_the_same_answer(config):
    x, w, b = data(70, 130, 100)
    torch.testing.assert_close(
        fused_linear(x, w, b, True, config=config),
        reference(x, w, b, True),
        rtol=1e-4,
        atol=1e-4,
    )


def test_the_autotuned_path_equals_eager():
    """The autotuner times every config the first time a shape appears, then reuses the winner."""
    x, w, b = data(64, 96, 80)
    torch.testing.assert_close(
        fused_linear(x, w, b, True), reference(x, w, b, True), rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(
        fused_linear(x, w, b, True), reference(x, w, b, True), rtol=1e-4, atol=1e-4
    )


def test_the_configs_are_distinct_and_start_small():
    cs = configs()
    keys = {tuple(sorted(c.kwargs.items())) + (c.num_warps, c.num_stages) for c in cs}
    assert len(keys) == len(cs) >= 6
    assert (
        min(c.kwargs["BLOCK_M"] for c in cs) <= 16
    )  # a batch of one should not pay for a 128 tile


def test_the_module_replaces_linear_and_relu():
    torch.manual_seed(0)
    linear = torch.nn.Linear(24, 12).to(DEVICE)
    fused = FusedLinear.from_linear(linear, relu=True)
    x = torch.randn(7, 24, device=DEVICE)
    torch.testing.assert_close(fused(x), torch.relu(linear(x)), rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(DEVICE != "cuda", reason="half precision is checked on CUDA only")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half_precision_accumulates_in_f32_and_keeps_the_input_type(dtype):
    x, w, b = data(64, 96, 256, dtype)
    out = fused_linear(x, w, b, True, config=(64, 64, 32))
    assert out.dtype == dtype
    torch.testing.assert_close(
        out.float(), reference(x.float(), w.float(), b.float()), rtol=2e-2, atol=2e-2
    )


@pytest.mark.parametrize(
    "shape", [(1, 40, 7), (3, 70, 300), (16, 64, 1000), (33, 17, 65)]
)
@pytest.mark.parametrize("split", [1, 2, 3, 7, 50])
@pytest.mark.parametrize("bias", [True, False])
def test_splitk_equals_eager_for_any_split_even_when_it_exceeds_the_blocks_of_k(
    shape, split, bias
):
    x, w, b = data(*shape, bias=bias)
    torch.testing.assert_close(
        fused_linear_splitk(x, w, b, True, tile=(16, 32, 32), split=split),
        reference(x, w, b, True),
        rtol=1e-4,
        atol=1e-4,
    )


def test_splitk_adds_the_bias_once_not_once_per_slice():
    x, w, b = data(4, 33, 256)
    one = fused_linear_splitk(x, w, b, False, tile=(16, 32, 32), split=1)
    eight = fused_linear_splitk(x, w, b, False, tile=(16, 32, 32), split=8)
    torch.testing.assert_close(eight, one, rtol=1e-4, atol=1e-4)
