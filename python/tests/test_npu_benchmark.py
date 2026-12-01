"""The NPU benchmark (T73): its data is what the benchmark gives, its rows are what the Python
reference says about the same programs, and docs/npu-benchmark.md says what the data says."""

import json
import re
from pathlib import Path

import numpy as np
import pytest
from npu_interp import execute, parse
from npu_reference import NpuConfig, ridge
from test_npu_dialect import to_mlir as layout_mlir
from test_npu_sim import SIM, simulate

from forge_importer import npu_benchmark as B
from forge_importer.execute import FORGE_OPT

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "npu-benchmark.md"
DATA = ROOT / "docs" / "data" / "npu-benchmark.json"
CFG = NpuConfig()
pytestmark = pytest.mark.skipif(
    not (SIM and SIM.exists() and FORGE_OPT and FORGE_OPT.exists()),
    reason="forge-npu-sim is not built",
)


def stored() -> dict:
    return json.loads(DATA.read_text())


def test_the_machine_constants_are_the_reference_config():
    assert B.PEAK_FLOPS_PER_CYCLE == CFG.peak_flops_per_cycle
    assert B.DMA_BYTES_PER_CYCLE == CFG.dma_bytes_per_cycle
    assert ridge(CFG) == B.RIDGE == 64


def test_the_stored_data_and_chart_are_what_the_benchmark_gives_now():
    fresh = B.collect()
    assert json.loads(json.dumps(fresh)) == stored()
    assert (
        B.roofline_chart(fresh)
        == (ROOT / "docs" / "img" / "npu-roofline.svg").read_text()
    )


# ---------------------------------------------------------------- the rows against the reference


@pytest.mark.parametrize("tile", [t for t in B.ROOFLINE_TILES if t != (32, 32, 32)])
@pytest.mark.parametrize("buffers", [1, 2])
def test_each_roofline_row_is_what_the_python_reference_says_of_the_same_program(
    tile, buffers
):
    """The program the compiler writes for the row, timed by the Python model instead: the same
    cycles, the same DMA bytes and the same matrix-unit busy time."""
    row = next(
        r
        for r in stored()["roofline"]
        if r["tile"] == list(tile) and r["buffers"] == buffers
    )
    program = B.compile_npu(
        B.matmul_text(*B.ROOFLINE_SHAPE, tile), buffers == 2, tiled=True
    )
    rng = np.random.default_rng(0)
    x, y = rng.normal(0, 1, (2, 512, 512)).astype(np.float32)
    _, ref = execute(parse(program), [x, y])
    assert row["cycles"] == ref.cycles
    assert row["dma_bytes"] == ref.dma_bytes
    assert row["busy"] == ref.busy
    assert row["sram_peak"] == ref.sram_peak


def test_the_roofline_table_of_the_note_from_the_simulator(tmp_path):
    """docs/npu-design.md's roofline table, whose columns the reference printed, reproduced from the
    C++ simulator running the same hand-laid programs."""
    from npu_reference import (  # noqa: F401
        F32,
        roofline_rows,
        sram_bytes_used,
        tiled_matmul,
    )
    from npu_reference import run as ref_run

    doc = (ROOT / "docs" / "npu-design.md").read_text()
    for tm, tn, tk in [(64, 64, 64), (128, 128, 128), (256, 256, 256), (512, 512, 32)]:
        cycles = []
        for buffers in (1, 2):
            if sram_bytes_used(CFG, tm, tn, tk, buffers) > CFG.sram_bytes:
                continue
            text = layout_mlir(512, 512, 512, tm, tn, tk, buffers)
            x, y = (
                np.random.default_rng(1).normal(0, 1, (2, 512, 512)).astype(np.float32)
            )
            _, rep = simulate(text, [x, y], tmp_path)
            ref = ref_run(
                CFG, tiled_matmul(CFG, 512, 512, 512, tm, tn, tk, buffers=buffers)
            )
            assert rep["cycles"] == ref.cycles
            cycles.append(rep["cycles"])
        assert f"| {cycles[0]} | {cycles[1]} |" in doc, (tm, tn, tk)


# ---------------------------------------------------------------- per forge op


def test_the_counters_per_forge_op_add_up_to_the_totals_and_match_the_python_sums(
    tmp_path,
):
    from test_npu_lowering import lowered, mlp_text, random_layers

    rng = np.random.default_rng(3)
    layers = random_layers(rng, [50, 41, 17, 9], [True, True, False])
    text = lowered(mlp_text(37, layers))
    x = rng.normal(0, 1, (37, 50)).astype(np.float32)
    _, rep = simulate(text, [x], tmp_path)
    groups = rep["by_origin"]
    assert [g["origin"] for g in groups] == [
        "forge.linear#0",
        "forge.linear#1",
        "forge.linear#2",
    ]
    assert sum(g["ops"] for g in groups) == len(rep["ops"])
    for key in ("dma_bytes", "dma_burst_bytes", "macs", "padded_macs"):
        assert sum(g[key] for g in groups) == rep[key], key
    for engine in ("dma", "mxu", "vpu"):
        assert sum(g["busy"][engine] for g in groups) == rep["busy"][engine]
    # the same sums from the Python reference, with the origins read from the text
    origins = re.findall(
        r'npu\.(?:dma\.load|dma\.store|matmul_tile|eltwise)[^\n]*npu\.origin = "([^"]+)"',
        text,
    )
    _, ref = execute(parse(text), [x])
    assert len(origins) == len(ref.per_op)
    for g in groups:
        mine = [i for i, o in enumerate(origins) if o == g["origin"]]
        assert g["ops"] == len(mine)
        assert g["start"] == min(ref.start[i] for i in mine)
        assert g["end"] == max(ref.end[i] for i in mine)
        for engine in ("dma", "mxu", "vpu"):
            assert g["busy"][engine] == sum(
                ref.end[i] - ref.start[i]
                for i in mine
                if ref.per_op[i]["engine"] == engine
            )
    # the layers are told apart: one matmul per tile step, each with its own macs
    assert [g["macs"] for g in groups] == [37 * 50 * 41, 37 * 41 * 17, 37 * 17 * 9]


# ---------------------------------------------------------------- the write-up


def test_the_tables_of_the_write_up_are_the_data():
    text, data = DOC.read_text(), stored()
    for row in B.roofline_table(data) + B.models_table(data) + B.layers_table(data):
        assert row in text.splitlines(), row


def test_the_first_paragraph_says_the_machine_is_invented_and_the_links_exist():
    text = DOC.read_text()
    first = text.split("\n\n")[1]
    assert first.startswith("**This machine is invented.**")
    targets = re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text)
    relative = [t for t in targets if not t.startswith(("http://", "https://"))]
    assert "img/npu-roofline.svg" in relative
    assert [t for t in relative if not (DOC.parent / t).exists()] == []


def test_the_numbers_in_the_prose_are_the_data_and_the_design_notes():
    text, data = DOC.read_text(), stored()
    note = (ROOT / "docs" / "npu-design.md").read_text()
    two = {tuple(r["tile"]): r for r in data["roofline"] if r["buffers"] == 2}
    one = {tuple(r["tile"]): r for r in data["roofline"] if r["buffers"] == 1}
    best = two[(512, 512, 32)]
    assert (one[(512, 512, 32)]["cycles"], best["cycles"]) == (233188, 168748)
    assert (
        f"{one[(512, 512, 32)]['cycles']:,} cycles with one buffer, {best['cycles']:,} with two"
        in text
    )
    # the gap to 100%: the cycles the matrix unit was not busy
    assert f"the gap to 100% is {best['cycles'] - best['busy']['mxu']:,} cycles" in text
    # against the note's fixed layout
    for tile, mine, theirs in [
        ((64, 64, 64), "19.7%", "19.2%"),
        ((128, 128, 128), "42.1%", "38.3%"),
        ((256, 256, 256), "71.9%", "56.6%"),
    ]:
        assert f"{two[tile]['mxu_utilisation'] * 100:.1f}%" == mine
        assert theirs in text and f"| {theirs} |" in note
    assert (
        "19.7%, 42.1% and 71.9% of the matrix unit against the note's 19.2%, 38.3% and 56.6%"
        in text
    )
    wide = two[(512, 512, 64)]
    assert (
        f"{wide['cycles']:,} cycles with two buffers against {best['cycles']:,}" in text
    )
    assert f"{wide['sram_peak'] - best['sram_peak']:,} more bytes" in text
    models = {(m["model"], m["batch"]): m for m in data["models"]}
    speed = [m["one_buffer_cycles"] / m["cycles"] for m in data["models"]]
    assert f"worth {min(speed):.1f}x to {max(speed):.1f}x" in text
    b1, b64 = models[("mnist-mlp", 1)], models[("mnist-mlp", 64)]
    assert (
        f"{b1['mxu_utilisation'] * 100:.1f}% of the matrix unit" in text
        and b1["bound"] == "memory"
    )
    assert (
        f"rises to {b64['mxu_utilisation'] * 100:.1f}%" in text
        and b64["bound"] == "memory"
    )
    f8, f128 = models[("ffn-512", 8)], models[("ffn-512", 128)]
    assert f"in {f128['cycles'] / f8['cycles']:.2f}x the cycles" in text
    assert [m["model"] for m in data["models"] if m["bound"] == "compute"] == [
        "ffn-1024"
    ]


def test_every_model_ran_correctly_so_the_data_has_every_row():
    data = stored()
    assert [(m["model"], m["batch"]) for m in data["models"]] == [
        (s.name, b) for s in B.MODELS for b in s.batches
    ]
    assert len(data["roofline"]) == 2 * len(B.ROOFLINE_TILES)
    assert all(m["cycles"] < m["one_buffer_cycles"] for m in data["models"])


def test_the_readme_quotes_the_roofline_row():
    readme = (ROOT / "README.md").read_text()
    best = {
        r["buffers"]: r for r in stored()["roofline"] if r["tile"] == [512, 512, 32]
    }
    assert (
        f"{best[1]['cycles']:,} cycles with one buffer and {best[2]['cycles']:,} with two"
        in readme
    )
    assert f"({best[2]['mxu_utilisation'] * 100:.1f}% of the matrix unit)" in readme
