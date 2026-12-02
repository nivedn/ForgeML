"""The INT8 write-up (T82): its data is what the benchmark gives, and docs/npu-int8.md says what
the data says."""

import json
import os
import re
from pathlib import Path

import numpy as np
import pytest
from test_npu_sim import SIM

from forge_importer import npu_int8 as I
from forge_importer.execute import FORGE_OPT

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "npu-int8.md"
DATA = ROOT / "docs" / "data" / "npu-int8.json"
pytestmark = pytest.mark.skipif(
    not (SIM and SIM.exists() and FORGE_OPT and FORGE_OPT.exists()),
    reason="forge-npu-sim is not built",
)


def stored() -> dict:
    return json.loads(DATA.read_text())


@pytest.mark.skipif(
    bool(os.environ.get("CI")),
    reason="the benchmark trains a network: the last digits depend on the CPU and torch build, so the data "
    "is exact only on the machine that made it (CI measured accuracy errors 1% off)",
)
def test_the_stored_data_and_chart_are_what_the_benchmark_gives_now():
    fresh = I.collect()
    assert json.loads(json.dumps(fresh)) == stored()
    assert I.chart(fresh) == (ROOT / "docs" / "img" / "npu-int8.svg").read_text()


def test_the_machine_constants_are_the_simulators_and_the_references():
    from npu_reference import NpuConfig

    assert stored()["machine"]["mxu_int8_k"] == NpuConfig().mxu_int8_k == 2


def test_int8_reads_fewer_bytes_and_every_row_was_checked_against_numpy():
    data = stored()
    assert [(r["model"], r["batch"]) for r in data["perf"]] == [
        (s.name, b) for s in I.MODELS for b in s.batches
    ]
    for r in data["perf"]:
        assert r["int8"]["dma_bytes"] < r["f32"]["dma_bytes"]
        assert r["int8"]["cycles"] < r["f32"]["cycles"]
        # the same program on a matrix unit no faster for int8 can only be as fast or slower
        assert r["int8_same_rate"]["cycles"] >= r["int8"]["cycles"]
        assert r["int8_same_rate"]["dma_bytes"] == r["int8"]["dma_bytes"]
        assert r["max_error"] < 0.03 * r["output_range"]
    assert data["accuracy"]["simulator_checked_samples"] == 64


def test_the_int8_rate_flag_changes_only_the_matrix_unit(tmp_path):
    """--int8-k=1 on one int8 layer: the matmul takes the f32 number of k steps, nothing else moves."""
    import subprocess

    import torch

    from forge_importer import execute, import_module
    from forge_importer import quantize as Q
    from forge_importer.npu_benchmark import simulate

    torch.manual_seed(0)
    model = torch.nn.Sequential(torch.nn.Linear(256, 128)).eval()
    x = torch.randn(64, 256)
    scales = Q.calibrate(model, [x])
    program = execute.forge_opt(
        Q.quantize(import_module(model, x), scales), "--forge-npu-pipeline"
    )
    _, fast = simulate(program, [x.numpy()], [(64, 128)])
    _, same = simulate(program, [x.numpy()], [(64, 128)], ("--int8-k=1",))
    assert fast["busy"]["mxu"] == 8 * 128 + 32 and same["busy"]["mxu"] == 8 * 256 + 32
    assert fast["dma_bytes"] == same["dma_bytes"]
    assert fast["busy"]["vpu"] == same["busy"]["vpu"]
    assert (
        subprocess.run(
            [str(SIM), "/dev/null", "--int8-k=0"], capture_output=True, check=False
        ).returncode
        != 0
    )


# ---------------------------------------------------------------- the write-up


def test_the_tables_of_the_write_up_are_the_data():
    text, data = DOC.read_text().splitlines(), stored()
    for row in (
        I.perf_table(data)
        + I.rate_table(data)
        + I.error_table(data)
        + I.accuracy_table(data)
    ):
        assert row in text, row


def test_the_first_paragraph_says_the_machine_and_the_data_are_invented_and_links_exist():
    text = DOC.read_text()
    first = text.split("\n\n")[1]
    assert first.startswith("**This machine is invented, and so is this data.**")
    assert "synthetic" in first
    targets = re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text)
    relative = [t for t in targets if not t.startswith(("http://", "https://"))]
    assert "img/npu-int8.svg" in relative
    assert [t for t in relative if not (DOC.parent / t).exists()] == []


def test_the_numbers_in_the_prose_are_the_data():
    text, data = DOC.read_text(), stored()
    perf = data["perf"]
    by = {(r["model"], r["batch"]): r for r in perf}
    lo, hi = min(r["speedup"] for r in perf), max(r["speedup"] for r in perf)
    assert f"The speedup is {lo:.2f}x to {hi:.2f}x" in text
    dlo, dhi = min(r["dma_ratio"] for r in perf), max(r["dma_ratio"] for r in perf)
    assert f"fall to {dlo:.2f} to {dhi:.2f} of f32's" in text
    big = by[("ffn-1024", 256)]
    assert (
        f"{big['f32']['cycles'] / big['int8_same_rate']['cycles']:.2f}x from the bytes alone"
        in text
    )
    assert (
        big["f32"]["cycles"] / big["int8_same_rate"]["cycles"] < 1.05
    )  # compute-bound: no gain
    assert f"its {big['speedup']:.2f}x is the factor of two" in text
    errs = [r["max_error"] / r["output_range"] * 100 for r in perf]
    assert f"{min(errs):.2f}% to {max(errs):.2f}% of the largest output" in text
    a = data["accuracy"]
    head = a["int8"]
    assert (
        f"Int8 costs {abs(a['float_accuracy'] - head['accuracy']) * 100:.3f} points"
        in text
    )
    assert (
        f"{head['accuracy'] * 100:.2f}% against {a['float_accuracy'] * 100:.2f}%"
        in text
    )
    worst = max(abs(a["float_accuracy"] - r["accuracy"]) for r in a["calibration"])
    assert f"within {worst * 100:.2f} points" in text
    first, last = a["calibration"][0], a["calibration"][-1]
    assert f"the largest logit is off by {first['max_logit_error']:.2f}" in text
    assert f"it is off by {last['max_logit_error']:.2f}" in text
    assert last["max_logit_error"] < first["max_logit_error"]
    assert np.isclose(head["agreement"], np.mean([r["agreement"] for r in a["calibration"][-3:]]), atol=0.01)  # fmt: skip
