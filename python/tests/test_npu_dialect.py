"""The npu dialect (T68) against the reference model of docs/npu-design.md.

The lit tests in test/Npu check each verifier on its own. These check that the dialect and the
reference are one machine: the constants agree, and the programs the reference runs are programs
the dialect accepts, with the SRAM high-water mark the reference reports.
"""

import re
import subprocess
from pathlib import Path

import pytest
from npu_programs import program
from npu_programs import to_mlir as mlir_of
from npu_reference import (
    F32,
    WORKED,
    NpuConfig,
    layout,
    run,
    sram_bytes_used,
    tiled_matmul,
)

from forge_importer.execute import FORGE_OPT

REPO = Path(__file__).resolve().parents[2]
CFG = NpuConfig()
HEADER = (REPO / "include" / "Npu" / "NpuConfig.h").read_text()

needs_tool = pytest.mark.skipif(
    not (FORGE_OPT and FORGE_OPT.exists()), reason="forge-opt is not built"
)


def test_the_header_constants_are_the_reference_config():
    def const(name: str) -> int:
        m = re.search(rf"constexpr \w+ {name} = ([^;]+);", HEADER)
        assert m, name
        return eval(m.group(1).split("//")[0])

    assert const("kSramBytes") == CFG.sram_bytes
    assert const("kAlign") == CFG.align
    assert const("kElementBytes") == F32
    # the tile limits of the pipeline are D5 of the note: staged + two accumulators = the SRAM
    assert const("kMatrixUnit") == CFG.mxu_rows == CFG.mxu_cols
    assert const("kStagedBudget") + 2 * const("kAccBudget") == CFG.sram_bytes


def test_the_lit_worked_example_has_the_layout_of_the_reference():
    text = (REPO / "test" / "Npu" / "worked_example.mlir").read_text()
    offsets = [
        int(x)
        for x in re.findall(
            r"^\s*%\w+ = npu\.sram\.alloc \{offset = (\d+) : i64\}", text, re.MULTILINE
        )
    ]
    a_at, b_at, c_at = layout(CFG, 64, 64, 64, buffers=2)
    # five buffers: two of A, two of B, and one C (the example needs only the first)
    assert offsets == [*a_at, *b_at, c_at[0]] == [0, 16384, 32768, 49152, 65536]
    peak = run(CFG, tiled_matmul(CFG, *WORKED, buffers=2)).sram_peak
    assert f"SRAM high-water mark {peak} bytes of {CFG.sram_bytes}" in text


# ---------------------------------------------------------------- reference programs as MLIR


def to_mlir(M, N, K, tm, tn, tk, buffers, c_offset_override=None) -> str:
    """The program tiled_matmul builds, as npu ops, at the slots of npu_reference.layout."""
    a_at, b_at, c_at = layout(CFG, tm, tn, tk, buffers)
    at = {"a": a_at, "b": b_at, "c": c_at}

    def offset_of(kind, slot):
        if kind == "c" and c_offset_override is not None:
            return c_offset_override
        return at[kind][slot]

    steps = program(M, N, K, tm, tn, tk, prefetch=False, buffers=buffers)
    return mlir_of(steps, M, N, K, offset_of)


def verify(text: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(FORGE_OPT), "--npu-verify-sram", "-o", "/dev/null"],
        input=text, capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip


SHAPES = [
    (64, 64, 128, 64, 64, 64),  # the worked example
    (100, 70, 90, 32, 32, 32),  # partial tiles on all three axes
    (512, 512, 512, 512, 512, 32),  # the tile of the roofline table: C is 1 MiB
    (256, 256, 256, 128, 128, 64),
    (10, 33, 7, 16, 16, 16),
]


@needs_tool
@pytest.mark.parametrize("buffers", [1, 2])
@pytest.mark.parametrize("shape", SHAPES)
def test_the_programs_of_the_reference_are_accepted_with_its_high_water_mark(
    shape, buffers
):
    tm, tn, tk = shape[3:]
    if sram_bytes_used(CFG, tm, tn, tk, buffers) > CFG.sram_bytes:
        pytest.skip("does not fit")
    ref = run(CFG, tiled_matmul(CFG, *shape, buffers=buffers))
    r = verify(to_mlir(*shape, buffers))
    assert r.returncode == 0, r.stderr
    assert f"SRAM high-water mark {ref.sram_peak} bytes of {CFG.sram_bytes}" in r.stderr


@needs_tool
def test_a_buffer_on_top_of_another_that_is_alive_is_rejected():
    # C at the offset of A in the same step: the matmul would read what it is writing
    text = to_mlir(64, 64, 64, 64, 64, 64, 1, c_offset_override=0)
    r = verify(text)
    assert r.returncode != 0
    assert "overlaps a buffer that is alive at the same time" in r.stderr


@needs_tool
def test_double_buffering_is_a_timing_choice_not_a_correctness_one():
    """One buffer and two are both legal programs: the hardware makes the second load wait (D2),
    so the verifier has no reason to reject the single-buffered layout."""
    for buffers in (1, 2):
        assert verify(to_mlir(64, 64, 128, 64, 64, 64, buffers)).returncode == 0
