"""INT8 on the simulated NPU (T81): an int8 matrix unit with int32 accumulation, and the vector
unit's dequantize, bias, relu and requantize in the epilogue of each layer.

A quantized model goes through the whole NPU pipeline and runs on the C++ simulator. Its output
is the numpy reference of T80 **to the bit** (the simulator writes raw float32, so nothing is
rounded by printing), and its time is the Python reference's to the cycle.
"""

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from npu_interp import parse
from npu_reference import NpuConfig, mxu_cycles
from test_npu_sim import SIM, agree, simulate
from test_quantize import mlp, parts

from forge_importer import import_module
from forge_importer import quantize as Q
from forge_importer.execute import FORGE_OPT

CFG = NpuConfig()
pytestmark = pytest.mark.skipif(
    not (SIM and SIM.exists() and FORGE_OPT and FORGE_OPT.exists()),
    reason="forge-npu-sim is not built",
)


def opt(text: str, *flags: str) -> str:
    r = subprocess.run(
        [str(FORGE_OPT), *flags],
        input=text,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr
    return r.stdout


def quantized(model, x: torch.Tensor, extra: list[torch.Tensor] | None = None):
    scales = Q.calibrate(model, [torch.randn(32, x.shape[1]) for _ in range(4)] + [x] + (extra or []))  # fmt: skip
    return Q.quantize(import_module(model, x), scales), scales


SMALL = [
    "--forge-tile=budget=8192 acc-budget=2048 min-tile=16",
    "--convert-forge-to-npu",
    "--npu-double-buffer",
    "--npu-plan-sram",
    "--npu-verify-sram",
]


@pytest.mark.parametrize("flags", [None, SMALL], ids=["npu-tiles", "many-tiles"])
@pytest.mark.parametrize(
    "dims", [(16, 12, 5), (9, 20, 20, 3), (33, 7), (6, 1), (70, 41, 17)]
)
def test_a_quantized_mlp_on_the_npu_is_the_numpy_reference_to_the_bit(
    dims, flags, tmp_path
):
    model = mlp(dims=dims)
    x = torch.randn(7, dims[0])
    text, scales = quantized(model, x)
    program = opt(text, *(flags or ["--forge-npu-pipeline"]))
    (out,), rep = agree(program, [x.numpy()], tmp_path, rtol=0, atol=0)
    ref = Q.reference_mlp(parts(model), x.numpy(), scales)
    assert np.array_equal(out, ref)
    assert rep["int8_macs"] == rep["macs"] > 0  # every matmul was int8
    want = model(x).detach().numpy()
    assert 0 < np.abs(out - want).max() < 0.05 * np.abs(want).max()


def test_an_input_beyond_the_calibrated_range_is_clipped_to_minus_127_not_128(tmp_path):
    """Calibrated on x, run on 50 x: the quantize on the vector unit clamps at +-127, as numpy."""
    model = mlp(dims=(16, 12, 5))
    x = torch.randn(7, 16)
    text, scales = quantized(model, x)
    big = 50 * x
    (out,), _ = agree(
        opt(text, "--forge-npu-pipeline"), [big.numpy()], tmp_path, rtol=0, atol=0
    )
    assert np.array_equal(out, Q.reference_mlp(parts(model), big.numpy(), scales))


def test_a_large_quantized_layer_still_fits_the_sram_because_the_accumulator_is_shared():
    """The i32 accumulator becomes an f32 copy of its own size, so the tile pass gives a qmatmul
    half the accumulator budget; with all of it two accumulators and two copies need 4 MiB."""
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(512, 1024)).eval()
    x = torch.randn(1024, 512)
    text, _ = quantized(model, x)
    r = subprocess.run(
        [str(FORGE_OPT), "--forge-npu-pipeline", "-o", "/dev/null"],
        input=text, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    assert "forge.tile" not in r.stdout
    plan = int(r.stderr.split("SRAM plan ")[1].split(" bytes")[0])
    assert 2**20 < plan <= 3 * 2**20


def test_the_simulator_and_the_python_interpreter_agree_on_a_wider_layer(tmp_path):
    torch.manual_seed(1)
    model = torch.nn.Sequential(torch.nn.Linear(200, 96), torch.nn.ReLU(), torch.nn.Linear(96, 30)).eval()  # fmt: skip
    x = torch.randn(40, 200)
    text, scales = quantized(model, x)
    (out,), rep = agree(
        opt(text, "--forge-npu-pipeline"), [x.numpy()], tmp_path, rtol=0, atol=0
    )
    assert np.array_equal(out, Q.reference_mlp(parts(model), x.numpy(), scales))
    assert rep["cycles"] > 0


# ---------------------------------------------------------------- what the NPU does with it


def ops_of(program: str):
    return parse(program).ops


def test_the_requantize_keeps_the_hidden_activation_in_ddr_as_one_byte_an_element(
    tmp_path,
):
    """Layer one's epilogue is dequantize, bias, relu, quantize, and it stores i8: the f32
    activation never goes to DDR. The only standalone quantize is the model's input."""
    model = mlp(dims=(16, 12, 5))
    x = torch.randn(7, 16)
    text, _ = quantized(model, x)
    program = opt(text, "--forge-npu-pipeline")
    lines = [ln.strip() for ln in program.splitlines()]
    stores = [ln for ln in lines if ln.startswith("npu.dma.store")]
    assert (
        len(stores) == 3
    )  # the input's quantize, layer one's requantized output, layer two's
    assert "memref<7x16xi8>" in stores[0] and "memref<7x12xi8>" in stores[1]
    assert "memref<7x5xf32>" in stores[2]
    assert (
        sum("npu.quantize" in ln for ln in lines) == 2
    )  # input, and layer one's epilogue
    assert sum("npu.dequantize" in ln for ln in lines) == 2
    _, rep = simulate(program, [x.numpy()], tmp_path)
    assert [g["origin"] for g in rep["by_origin"]] == ["forge.quantize#0", "forge.qlinear#1", "forge.qlinear#2"]  # fmt: skip


def test_the_bytes_and_cycles_of_one_layer_are_what_the_design_says(tmp_path):
    """64 x 256 x 128: one tile. The matmul takes ceil(256 / 2) k steps (int8 is 2 a cycle) and its
    operands are a byte an element; the f32 layer takes 256 and four bytes."""
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(256, 128)).eval()
    x = torch.randn(64, 256)
    text, _ = quantized(model, x)
    _, rep = simulate(opt(text, "--forge-npu-pipeline"), [x.numpy()], tmp_path)
    # DMA: the input quantize in (f32) and out (i8); then A and the weights as i8, the scales and
    # the bias as f32 rows, and the f32 result out
    quantize = 64 * 256 * 4 + 64 * 256
    layer = 64 * 256 + 256 * 128 + 128 * 4 + 128 * 4 + 64 * 128 * 4
    assert rep["dma_bytes"] == quantize + layer == 164_864
    f32 = opt(import_module(model, x), "--forge-npu-pipeline")
    _, ref = simulate(f32, [x.numpy()], tmp_path)
    assert (
        ref["dma_bytes"]
        == 64 * 256 * 4 + 256 * 128 * 4 + 128 * 4 + 64 * 128 * 4
        == 229_888
    )
    assert rep["dma_bytes"] < ref["dma_bytes"]
    # the matrix unit: 64 x 128 is 2 x 4 blocks of 32 x 32, 128 k steps each, plus the drain
    assert (
        rep["busy"]["mxu"] == mxu_cycles(CFG, 64, 128, 256, int8=True) == 8 * 128 + 32
    )
    assert ref["busy"]["mxu"] == mxu_cycles(CFG, 64, 128, 256) == 8 * 256 + 32
    assert rep["int8_macs"] == rep["macs"] == 64 * 256 * 128


def test_the_vector_unit_costs_of_the_epilogue_are_charged(tmp_path):
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(32, 64), torch.nn.ReLU()).eval()
    x = torch.randn(16, 32)
    text, _ = quantized(model, x)
    _, rep = simulate(opt(text, "--forge-npu-pipeline"), [x.numpy()], tmp_path)
    vpu = [o for o in rep["ops"] if o["engine"] == "vpu"]
    # quantize the input (16 x 32), dequantize, bias, relu (16 x 64 each)
    assert [o["op"] for o in vpu] == ["quant", "dequant", "bias", "relu"]
    assert [o["end"] - o["start"] for o in vpu] == [8 + 512 // 64, 8 + 1024 // 64, 8 + 1024 // 64, 8 + 1024 // 64]  # fmt: skip


# ---------------------------------------------------------------- what it refuses


def error_of(text: str) -> str:
    r = subprocess.run(
        [str(FORGE_OPT), "--forge-npu-pipeline", "--mlir-print-op-on-diagnostic=false"],
        input=text, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert r.returncode != 0, r.stdout
    return r.stderr


HEAD = "func.func @main(%x: tensor<4x8xf32>) -> tensor<4x3xf32> {\n"
W = '  %w = forge.const dense<"0x' + "01" * 24 + '"> : tensor<8x3xi8>\n'
Q8 = "  %q = forge.quantize %x {scale = [0.1 : f32]} : (tensor<4x8xf32>) -> tensor<4x8xi8>\n"
ACC = "  %a = forge.qmatmul %q, %w : (tensor<4x8xi8>, tensor<8x3xi8>) -> tensor<4x3xi32>\n"
DEQ = "  %d = forge.dequantize %a {scale = [0.5 : f32]} : (tensor<4x3xi32>) -> tensor<4x3xf32>\n"
RET = "  return %d : tensor<4x3xf32>\n}\n"


def test_it_refuses_a_qmatmul_that_is_not_the_layer_forge_quantize_makes():
    two_users = HEAD + W + Q8 + ACC + DEQ + "  %e = forge.dequantize %a {scale = [0.5 : f32]} : (tensor<4x3xi32>) -> tensor<4x3xf32>\n  %s = forge.add %d, %e : (tensor<4x3xf32>, tensor<4x3xf32>) -> tensor<4x3xf32>\n  return %s : tensor<4x3xf32>\n}\n"  # fmt: skip
    assert "a qmatmul must be followed by forge.dequantize alone" in error_of(two_users)
    not_quantized = (
        "func.func @main(%q: tensor<4x8xi8>) -> tensor<4x3xf32> {\n" + W
        + ACC + DEQ + RET
    )  # fmt: skip
    assert "must come from forge.quantize" in error_of(not_quantized)
    per_channel = HEAD + W + "  %q = forge.quantize %x {scale = [0.1 : f32, 0.2 : f32, 0.3 : f32, 0.4 : f32], axis = 0 : i64} : (tensor<4x8xf32>) -> tensor<4x8xi8>\n" + ACC + DEQ + RET  # fmt: skip
    assert "single one on the NPU" in error_of(per_channel)


def layer_rows() -> list[str]:
    """f32 and int8 for one layer, 64 x 256 x 128, as the simulator reports them."""
    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(256, 128)).eval()
    x = torch.randn(64, 256)
    text, _ = quantized(model, x)
    rows = []
    for name, program in (
        ("f32", opt(import_module(model, x), "--forge-npu-pipeline")),
        ("int8", opt(text, "--forge-npu-pipeline")),
    ):
        with tempfile.TemporaryDirectory() as tmp:
            _, rep = simulate(program, [x.numpy()], Path(tmp))
        rows.append(
            f"| {name} | {rep['dma_bytes']:,} | {rep['busy']['mxu']:,} | {rep['busy']['vpu']:,} "
            f"| {rep['cycles']:,} | {rep['sram_peak']:,} |"
        )
    return rows


def test_the_table_of_the_note_is_what_the_simulator_reports():
    doc = (Path(__file__).resolve().parents[2] / "docs" / "npu-design.md").read_text()
    for row in layer_rows():
        assert row in doc.splitlines(), row


if __name__ == "__main__":
    print("\n".join(layer_rows()))
