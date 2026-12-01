"""Convolution on the simulated NPU (T79): im2col tiles DMA-ed into SRAM and run on the matmul.

The host builds the im2col matrix in DDR (npu.host.im2col, no NPU time) and the NPU loads tiles of
it like any matrix, so the inflated bytes show up in the DMA counters. These tests run compiled
PyTorch convolutions on the C++ simulator and on the Python reference, and compare with PyTorch.
"""

import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch
from npu_direct_conv import Conv, direct_conv
from npu_interp import parse
from npu_reference import NpuConfig
from test_npu_sim import SIM, agree
from torch import nn

from forge_importer import import_module
from forge_importer.execute import FORGE_OPT

pytestmark = pytest.mark.skipif(
    not (SIM and SIM.exists() and FORGE_OPT and FORGE_OPT.exists()),
    reason="forge-npu-sim is not built",
)


def compile_conv(model: nn.Module, x: torch.Tensor, *flags: str) -> str:
    text = import_module(model, x)
    r = subprocess.run(
        [str(FORGE_OPT), *(flags or ["--forge-npu-pipeline"])],
        input=text, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    return r.stdout


def run_conv(model, x, tmp_path, *flags):
    model = model.eval()
    text = compile_conv(model, x, *flags)
    c, h, w = x.shape[1:]
    (out,), rep = agree(
        text, [x.numpy().reshape(c * h, w)], tmp_path, rtol=1e-4, atol=1e-4
    )
    want = model(x).detach().numpy()
    np.testing.assert_allclose(out.reshape(want.shape), want, rtol=1e-4, atol=1e-4)
    return text, rep, want


def models():
    torch.manual_seed(0)
    return {
        "3x3 pad 1, relu": (nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU()), (1, 1, 8, 8)),
        "rectangular, strided": (nn.Conv2d(2, 3, (3, 2), stride=(2, 1), padding=(1, 0)), (1, 2, 9, 7)),
        "1x1": (nn.Conv2d(5, 7, 1), (1, 5, 6, 6)),
        "no bias": (nn.Conv2d(3, 4, 3, bias=False), (1, 3, 7, 7)),
        "three in a row": (
            nn.Sequential(nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 6, 3, stride=2),
                          nn.ReLU(), nn.Conv2d(6, 3, 1)),
            (1, 1, 12, 12),
        ),
        "many tiles": (nn.Sequential(nn.Conv2d(8, 16, 3), nn.ReLU()), (1, 8, 32, 32)),
    }  # fmt: skip


MODELS = models()


@pytest.mark.parametrize("name", list(MODELS))
def test_a_compiled_convolution_gives_pytorchs_answer_and_the_references_time(
    name, tmp_path
):
    model, shape = MODELS[name]
    x = torch.randn(*shape, generator=torch.Generator().manual_seed(1))
    _, rep, _ = run_conv(model, x, tmp_path)
    assert rep["cycles"] > 0 and rep["macs"] > 0
    assert rep["sram_peak"] <= 3 * 2**20


# ---------------------------------------------------------------- the bytes of the im2col matrix


def test_the_im2col_bytes_are_in_the_dma_counters_and_the_host_counter(tmp_path):
    """3 x 3 over 1 x 8 x 8 with padding 1: 64 rows of 9 values. The NPU loads all of them (nine
    times the 256 bytes of the image), the host wrote them, and writes the 2 x 8 x 8 result."""
    model = nn.Conv2d(1, 2, 3, padding=1)
    x = torch.randn(1, 1, 8, 8)
    _, rep, _ = run_conv(model, x, tmp_path)
    cols = 64 * 9 * 4
    image = 1 * 8 * 8 * 4
    result = 2 * 64 * 4
    assert cols == 9 * image
    conv, nchw = rep["by_origin"][0], rep["by_origin"][-1]
    assert conv["origin"] == "forge.conv2d#0" and nchw["origin"] == "host.to_nchw"
    assert conv["host_bytes"] == cols and nchw["host_bytes"] == result
    assert rep["host_bytes"] == cols + result
    # the A matrix is loaded once per output tile: at least its bytes, 9x the image's
    assert conv["dma_bytes"] >= cols
    assert rep["dma_bytes"] >= cols + result
    # and the host bytes are not DMA bytes
    assert rep["dma_bytes"] == sum(o["dma_bytes"] for o in rep["ops"])
    assert [o["engine"] for o in rep["ops"]].count("host") == 2


def test_the_host_takes_no_time_but_makes_the_next_layer_wait(tmp_path):
    """The second convolution reads what the first stored: its host im2col starts when the last
    store has ended, takes no cycles, and its loads start after it."""
    model, shape = MODELS["three in a row"]
    x = torch.randn(*shape, generator=torch.Generator().manual_seed(1))
    _, rep, _ = run_conv(model, x, tmp_path)
    ops = rep["ops"]
    hosts = [i for i, o in enumerate(ops) if o["engine"] == "host"]
    assert len(hosts) == 4  # three im2col and the final layout
    assert all(ops[i]["start"] == ops[i]["end"] for i in hosts)
    second = hosts[1]
    stores_before = [o["end"] for o in ops[:second] if o["op"] == "store"]
    assert ops[second]["start"] == max(stores_before)
    loads_after = [o for o in ops[second + 1 :] if o["op"] == "load"]
    cols_loads = [o for o in loads_after if o["start"] >= ops[second]["end"]]
    assert cols_loads  # the loads of its matrix come after it


def test_the_double_buffer_pass_keeps_the_loads_of_a_matrix_behind_the_host_that_builds_it(
    tmp_path,
):
    model, shape = MODELS["three in a row"]
    x = torch.randn(*shape, generator=torch.Generator().manual_seed(1))
    text = compile_conv(model.eval(), x)
    # the lines of the program, in order: a load of a host-built matrix is after its host op
    lines = [line.strip() for line in text.splitlines()]
    for i, line in enumerate(lines):
        m = re.match(r"npu\.host\.\w+ \S+ to (%\w+)", line)
        if m:
            written = m.group(1)
            earlier = [
                ln
                for ln in lines[:i]
                if re.match(rf"npu\.dma\.load {re.escape(written)}\[", ln)
            ]
            assert earlier == [], (written, earlier)
    # and the loads did move ahead elsewhere: the conv is faster than without the pass
    one = compile_conv(
        model, x, "--forge-im2col", "--forge-fuse", "--forge-tile=budget=1048576 acc-budget=1048576 min-tile=32",
        "--convert-forge-to-npu", "--npu-plan-sram",
    )  # fmt: skip
    c, h, w = x.shape[1:]
    _, slow = agree(one, [x.numpy().reshape(c * h, w)], tmp_path)
    _, fast = agree(text, [x.numpy().reshape(c * h, w)], tmp_path)
    assert fast["cycles"] < slow["cycles"]


def test_a_relu_after_a_convolution_joins_its_matmul():
    model = nn.Sequential(
        nn.Conv2d(1, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 2, 3), nn.ReLU()
    )
    text = compile_conv(model, torch.randn(1, 1, 8, 8))
    prog = parse(text)
    relus = [op for op in prog.ops if op[0] == "eltwise" and op[1] == "relu"]
    assert len(relus) == 2  # one per output tile of each convolution, one tile each


# ---------------------------------------------------------------- what it refuses


def error_of(text: str) -> str:
    r = subprocess.run(
        [str(FORGE_OPT), "--forge-npu-pipeline", "--mlir-print-op-on-diagnostic=false"],
        input=text, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert r.returncode != 0, r.stdout
    return r.stderr


def test_a_convolution_cannot_feed_a_matmul_and_a_batch_is_refused():
    flatten_then_linear = (
        "func.func @main(%x: tensor<1x1x8x8xf32>, %l: tensor<72x3xf32>) -> tensor<1x3xf32> {\n"
        "  %w = forge.const dense<0.5> : tensor<2x1x3x3xf32>\n"
        "  %c = forge.conv2d %x, %w {padding = array<i64: 0, 0>, strides = array<i64: 1, 1>} : "
        "(tensor<1x1x8x8xf32>, tensor<2x1x3x3xf32>) -> tensor<1x2x6x6xf32>\n"
        "  %f = forge.reshape %c : (tensor<1x2x6x6xf32>) -> tensor<1x72xf32>\n"
        "  %o = forge.matmul %f, %l : (tensor<1x72xf32>, tensor<72x3xf32>) -> tensor<1x3xf32>\n"
        "  return %o : tensor<1x3xf32>\n}\n"
    )
    assert "reshape of a run-time value" in error_of(flatten_then_linear)
    batch = import_module(nn.Conv2d(1, 2, 3).eval(), torch.randn(2, 1, 8, 8))
    assert "--forge-im2col rewrites a single image only" in error_of(batch)


def convs_of(model: nn.Module, shape: tuple[int, ...]) -> list[Conv]:
    """The convolutions of a model of the table, with the shapes they see."""
    modules = [model] if isinstance(model, nn.Conv2d) else list(model)
    _, c, h, w = shape
    convs = []
    for i, m in enumerate(modules):
        if isinstance(m, nn.Conv2d):
            relu = i + 1 < len(modules) and isinstance(modules[i + 1], nn.ReLU)
            conv = Conv(c, h, w, m.out_channels, m.kernel_size, m.stride, m.padding, m.bias is not None, relu)  # fmt: skip
            convs.append(conv)
            c, (h, w) = m.out_channels, conv.out
    return convs


def direct_rows() -> list[str]:
    """Each convolution run as the im2col program (simulated) and as the direct program the
    reference estimates; for a chain of convolutions the direct layers are summed."""
    cfg = NpuConfig()
    rows = []
    for name, (model, shape) in MODELS.items():
        x = torch.randn(*shape, generator=torch.Generator().manual_seed(1))
        with tempfile.TemporaryDirectory() as tmp:
            _, rep, _ = run_conv(model, x, Path(tmp))
        direct = [direct_conv(cfg, c, True)[1] for c in convs_of(model, shape)]
        per_tap = [direct_conv(cfg, c, False)[1] for c in convs_of(model, shape)]
        rows.append(
            f"| {name} | {rep['cycles']:,} | {rep['dma_bytes']:,} | {rep['dma_burst_bytes']:,} "
            f"| {sum(r.cycles for r in direct):,} | {sum(r.dma_bytes for r in direct):,} "
            f"| {sum(r.dma_burst_bytes for r in direct):,} | {sum(r.cycles for r in per_tap):,} |"
        )
    return rows


def test_a_direct_convolution_is_costed_by_the_same_model_and_the_numbers_are_checkable():
    """3 x 3 over 1 x 8 x 8, padding 1, 4 channels, one block: the bytes are the weights, the bias,
    the 64 pixels of the image and the 64 x 4 result, and every DMA row below 64 bytes is a burst."""
    cfg = NpuConfig()
    conv = Conv(1, 8, 8, 4, (3, 3), padding=(1, 1), relu=True)
    _, rep = direct_conv(cfg, conv)
    assert rep.dma_bytes == 9 * 4 * 4 + 4 * 4 + 64 * 1 * 4 + 64 * 4 * 4 == 1440
    assert rep.dma_burst_bytes == 64 * (9 + 1 + 64 + 64) == 8832
    assert rep.macs == 64 * 9 * 4 == 2304
    assert (
        rep.busy["mxu"] == 2 * 1 * 9 + 32
    )  # 64 x 4 is 2 x 1 blocks of 32 x 32, nine k steps, a drain
    # one instruction a tap pays the drain nine times
    assert direct_conv(cfg, conv, streamed=False)[1].busy["mxu"] == 9 * (2 * 1 * 1 + 32)


def test_the_estimate_loads_each_row_of_the_image_once_per_block_and_not_the_padding():
    cfg = NpuConfig()
    conv = Conv(1, 8, 8, 4, (3, 3), padding=(1, 1))
    ops, _ = direct_conv(cfg, conv)
    loaded = [op for op in ops if op.name.startswith("rows")]
    assert [op.name for op in loaded] == [
        "rows 0..8"
    ]  # the whole image, the padding is free
    assert loaded[0].dma_bytes == 8 * 8 * 1 * 4


def test_the_direct_estimate_has_the_same_macs_and_asks_for_no_more_bytes_than_im2col():
    cfg = NpuConfig()
    for model, shape in MODELS.values():
        x = torch.randn(*shape, generator=torch.Generator().manual_seed(1))
        with tempfile.TemporaryDirectory() as tmp:
            _, rep, _ = run_conv(model, x, Path(tmp))
        direct = [direct_conv(cfg, c)[1] for c in convs_of(model, shape)]
        assert sum(r.macs for r in direct) == rep["macs"]
        assert sum(r.dma_bytes for r in direct) <= rep["dma_bytes"]


def table_rows() -> list[str]:
    rows = []
    for name, (model, shape) in MODELS.items():
        x = torch.randn(*shape, generator=torch.Generator().manual_seed(1))
        with tempfile.TemporaryDirectory() as tmp:
            _, rep, _ = run_conv(model, x, Path(tmp))
        convs = [g for g in rep["by_origin"] if g["origin"].startswith("forge.conv2d")]
        rows.append(
            f"| {name} | {shape[1]} x {shape[2]} x {shape[3]} | {len(convs)} "
            f"| {convs[0]['host_bytes'] / (x.numel() * 4):.1f}x | {rep['host_bytes']:,} "
            f"| {rep['dma_bytes']:,} | {rep['macs']:,} | {rep['cycles']:,} "
            f"| {rep['mxu_utilisation'] * 100:.1f}% |"
        )
    return rows


def test_the_table_of_the_note_is_what_the_simulator_reports():
    doc = (Path(__file__).resolve().parents[2] / "docs" / "npu-design.md").read_text()
    for row in table_rows():
        assert row in doc.splitlines(), row
    for row in direct_rows():
        assert row in doc.splitlines(), row


if __name__ == "__main__":
    print("\n".join(table_rows()))
    print("\n".join(direct_rows()))
