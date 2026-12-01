"""T45: the kernels of kernels/basics.py against torch, on whatever GPU there is."""

import pytest
import torch

pytest.importorskip("triton")
from kernels import basics, device

try:
    DEVICE = device()
except RuntimeError:
    pytest.skip("no GPU", allow_module_level=True)


@pytest.mark.parametrize("n", [1, 255, 256, 257, 10_000])
def test_vector_add_equals_torch_including_the_partial_last_block(n):
    x, y = torch.randn(2, n, device=DEVICE)
    assert torch.equal(basics.vector_add(x, y), x + y)


@pytest.mark.parametrize("shape", [(1, 1), (3, 5), (4, 128), (7, 1000)])
def test_softmax_equals_torch_and_rows_sum_to_one(shape):
    x = 5 * torch.randn(*shape, device=DEVICE)
    out = basics.softmax(x)
    torch.testing.assert_close(out, torch.softmax(x, dim=-1), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(
        out.sum(-1), torch.ones(shape[0], device=DEVICE), rtol=1e-5, atol=1e-5
    )


def test_softmax_does_not_overflow_on_large_inputs():
    x = torch.tensor([[1000.0, 1001.0, 1002.0]], device=DEVICE)
    torch.testing.assert_close(basics.softmax(x), torch.softmax(x, dim=-1))


@pytest.mark.parametrize(
    "shape", [(32, 32, 32), (33, 17, 65), (100, 70, 90), (1, 40, 7)]
)
def test_matmul_equals_torch_on_shapes_that_do_not_divide_the_tile(shape):
    m, n, k = shape
    a, b = torch.randn(m, k, device=DEVICE), torch.randn(k, n, device=DEVICE)
    torch.testing.assert_close(basics.matmul(a, b), a @ b, rtol=1e-4, atol=1e-4)
