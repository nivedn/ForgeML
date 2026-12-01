"""The C++ simulator (T72, tools/forge-npu-sim) against the reference model and PyTorch.

npu_reference.py is the cost model of the design note and npu_interp.py runs a printed program on
numpy and times it there. forge-npu-sim does both in C++. So for every program here the two must
agree: the same outputs (to float32 rounding), and the same cycles, counters and start and end
cycle of every single op. Random programs, with buffers on top of each other, make the hazards of
every kind happen.
"""

import json
import random
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from npu_interp import execute, parse
from npu_programs import program, to_mlir
from npu_reference import WORKED, NpuConfig, run, tiled_matmul
from test_npu_double_buffer import LARGE, SHAPES, matmul_text, operands
from test_npu_lowering import MODELS, SMALL_TILES, lowered, mlp_text, random_layers
from torch import nn

from forge_importer import import_module
from forge_importer.execute import FORGE_OPT

REPO = Path(__file__).resolve().parents[2]
SIM = FORGE_OPT.parent / "forge-npu-sim" if FORGE_OPT else None
CFG = NpuConfig()
pytestmark = pytest.mark.skipif(
    not (SIM and SIM.exists() and FORGE_OPT.exists()),
    reason="forge-npu-sim is not built",
)


def simulate(text: str, inputs: list[np.ndarray], tmp_path: Path):
    """Runs forge-npu-sim on `text`: (the output arrays, the JSON report)."""
    prog = tmp_path / "prog.mlir"
    prog.write_text(text)
    args = [str(SIM), str(prog), "--out-dir", str(tmp_path)]
    for i, x in enumerate(inputs):
        path = tmp_path / f"in{i}.bin"
        path.write_bytes(np.ascontiguousarray(x, dtype="<f4").tobytes())
        args += ["--in", str(path)]
    r = subprocess.run(args, capture_output=True, text=True, timeout=300, check=False)
    assert r.returncode == 0, r.stderr
    shapes = [shape for _, shape in parse(text).args][len(inputs) :]
    outs = [
        np.frombuffer((tmp_path / f"out{i}.bin").read_bytes(), dtype="<f4").reshape(s)
        for i, s in enumerate(shapes)
    ]
    return outs, json.loads(r.stdout)


def agree(text: str, inputs: list[np.ndarray], tmp_path: Path, rtol=1e-4, atol=1e-4):
    """The simulator and the Python reference give the same outputs and the same time, op by op."""
    outs, rep = simulate(text, inputs, tmp_path)
    want, ref = execute(parse(text), inputs)
    for got, exp in zip(outs, want, strict=True):
        np.testing.assert_allclose(got, exp, rtol=rtol, atol=atol, equal_nan=True)
    assert rep["cycles"] == ref.cycles
    assert rep["busy"] == ref.busy
    for key in (
        "dma_bytes",
        "dma_burst_bytes",
        "macs",
        "padded_macs",
        "sram_peak",
        "int8_macs",
    ):
        assert rep[key] == getattr(ref, key), key
    assert rep["mxu_utilisation"] == pytest.approx(ref.mxu_utilisation, abs=1e-6)
    assert [(o["op"], o["engine"], o["start"], o["end"]) for o in rep["ops"]] == [
        (p["op"], p["engine"], p["start"], p["end"]) for p in ref.per_op
    ]
    return outs, rep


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


def test_the_defaults_of_the_simulator_are_the_reference_config():
    header = (REPO / "standalone" / "npu_sim" / "sim.h").read_text()

    def const(name: str) -> int:
        m = re.search(rf"int64_t {name} = ([^;]+);", header)
        assert m, name
        return eval(m.group(1).replace("*", "*"))

    for name, want in [
        ("sram_bytes", CFG.sram_bytes), ("align", CFG.align), ("dma_setup", CFG.dma_setup),
        ("burst_bytes", CFG.burst_bytes), ("burst_cycles", CFG.burst_cycles),
        ("mxu_rows", CFG.mxu_rows), ("mxu_cols", CFG.mxu_cols), ("mxu_drain", CFG.mxu_drain),
        ("mxu_int8_k", CFG.mxu_int8_k),
        ("vpu_lanes", CFG.vpu_lanes), ("vpu_latency", CFG.vpu_latency),
    ]:  # fmt: skip
        assert const(name) == want, name


# ---------------------------------------------------------------- the tables of the note


@pytest.mark.parametrize("db", [False, True], ids=["one-buffer", "double-buffered"])
@pytest.mark.parametrize("shape", SHAPES)
def test_matmul_programs_take_the_cycles_of_the_note(shape, db, tmp_path):
    flags = (["--npu-double-buffer"] if db else []) + [
        "--npu-plan-sram", "--npu-verify-sram",
    ]  # fmt: skip
    text = opt(to_mlir(program(*shape, prefetch=False), *shape[:3]), *flags)
    a, b = operands(shape)
    (c,), rep = agree(text, [a, b], tmp_path)
    np.testing.assert_allclose(c, a @ b, rtol=1e-3, atol=1e-3)
    want = {
        (False, 0): 3636, (True, 0): 3348, (False, 3): 233188, (True, 3): 168748,
        (False, 4): 1179, (True, 4): 1062,
    }  # fmt: skip
    if (db, SHAPES.index(shape)) in want:
        assert rep["cycles"] == want[(db, SHAPES.index(shape))]


@pytest.mark.parametrize("buffers", [1, 2])
def test_the_worked_example_op_by_op(buffers, tmp_path):
    """The table of the design note: when each op starts and ends, from the C++ simulator, equals
    the reference's rows for the hand-built program of one or two buffers (the double-buffered
    program issues its loads in another order, so the rows are compared as a set)."""
    flags = (["--npu-double-buffer"] if buffers == 2 else []) + ["--npu-plan-sram"]
    text = opt(to_mlir(program(*WORKED, prefetch=False), *WORKED[:3]), *flags)
    a, b = operands(WORKED)
    _, rep = simulate(text, [a, b], tmp_path)
    ref = run(CFG, tiled_matmul(CFG, *WORKED, buffers=buffers))
    assert rep["cycles"] == ref.cycles == (3348 if buffers == 2 else 3636)
    assert sorted((o["engine"], o["start"], o["end"]) for o in rep["ops"]) == sorted(
        (p["engine"], p["start"], p["end"]) for p in ref.per_op
    )


# ---------------------------------------------------------------- compiled models


@pytest.mark.parametrize("flags", [None, SMALL_TILES], ids=["npu-tiles", "small-tiles"])
@pytest.mark.parametrize("rows,dims,relus", MODELS)
def test_a_lowered_mlp_runs_the_same_in_cpp_and_in_python(
    rows, dims, relus, flags, tmp_path
):
    rng = np.random.default_rng(rows + sum(dims))
    layers = random_layers(rng, dims, relus)
    x = rng.normal(0, 1, (rows, dims[0])).astype(np.float32)
    text = lowered(mlp_text(rows, layers), *(flags or []))
    (out,), rep = agree(text, [x], tmp_path)
    ref = x
    for w, b, relu in layers:
        ref = ref @ w.T + b
        ref = np.maximum(ref, 0) if relu else ref
    np.testing.assert_allclose(out, ref, rtol=1e-4, atol=1e-4)
    assert rep["cycles"] > 0 and rep["sram_peak"] <= CFG.sram_bytes


@pytest.mark.parametrize(
    "layers",
    [
        [nn.Linear(10, 7), nn.ReLU(), nn.Linear(7, 3)],
        [nn.Linear(33, 65), nn.ReLU(), nn.Linear(65, 20), nn.ReLU(), nn.Linear(20, 5)],
    ],
)
def test_a_pytorch_model_gives_pytorchs_answer_on_the_simulator(layers, tmp_path):
    torch.manual_seed(0)
    model = nn.Sequential(*layers).eval()
    x = torch.randn(6, layers[0].in_features)
    text = lowered(import_module(model, x), *SMALL_TILES)
    (out,), rep = agree(text, [x.numpy()], tmp_path)
    np.testing.assert_allclose(out, model(x).detach().numpy(), rtol=1e-4, atol=1e-4)
    assert rep["dma_bytes"] > 0 and rep["macs"] > 0


def test_the_roofline_row_from_a_forge_matmul(tmp_path):
    x, y = operands((512, 512, 512))
    text = lowered(matmul_text(512, 512, 512))
    (c,), rep = agree(text, [x, y], tmp_path, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(c, x @ y, rtol=1e-3, atol=1e-3)
    assert (rep["cycles"], rep["sram_peak"], rep["macs"]) == (168748, 1_310_720, 512**3)
    assert rep["mxu_utilisation"] == pytest.approx(0.7768, abs=1e-4)


@pytest.mark.parametrize("shape", LARGE)
def test_larger_shapes_are_the_same_in_cpp_and_in_python(shape, tmp_path):
    x, y = operands(shape)
    agree(lowered(matmul_text(*shape)), [x, y], tmp_path, rtol=2e-3, atol=2e-3)


# ---------------------------------------------------------------- random programs


MATRICES = ["%x", "%y", "%o"]  # all three are read and written, so DDR has hazards too


def random_program(rng: random.Random, groups: int) -> str:
    """Matmul groups (loads, matmul, bias and relu, store) with buffers at random offsets, so they
    land on each other, and the groups' ops interleaved at random. Both implementations run the
    ops in program order, so the data is whatever that order makes it, and the hazards are all
    kinds: a load on bytes a matmul reads, two matmuls writing the same C, a store of a buffer
    still being written, and (the three DDR matrices are read and written) a load of bytes a
    store has not finished writing."""
    n_x = 40  # small matrices, so windows land on each other
    allocs, sequences, idx = [], [], {0}

    def const(v):
        idx.add(v)
        return f"%i{v}"

    def buf(rows, cols):
        name = f"%b{len(allocs)}"
        off = 64 * rng.randint(0, 6000)
        allocs.append(
            f"  {name} = npu.sram.alloc {{offset = {off} : i64}} : memref<{rows}x{cols}xf32, 1>"
        )
        return name

    for _ in range(groups):
        m, k, n = (rng.randint(1, 32) for _ in range(3))
        a, b, c = buf(m, k), buf(k, n), buf(m, n)
        ty = lambda r, cc: f"memref<{r}x{cc}xf32, 1>"
        seq = [
            f"  npu.dma.load {rng.choice(MATRICES)}[{const(rng.randint(0, n_x - m))}, {const(rng.randint(0, n_x - k))}] to {a} : memref<{n_x}x{n_x}xf32> to {ty(m, k)}",
            f"  npu.dma.load {rng.choice(MATRICES)}[{const(rng.randint(0, n_x - k))}, {const(rng.randint(0, n_x - n))}] to {b} : memref<{n_x}x{n_x}xf32> to {ty(k, n)}",
        ]  # fmt: skip
        for _step in range(rng.randint(1, 2)):
            acc = " {accumulate}" if rng.random() < 0.5 else ""
            seq.append(
                f"  npu.matmul_tile {a}, {b}, {c}{acc} : {ty(m, k)}, {ty(k, n)}, {ty(m, n)}"
            )
        if rng.random() < 0.5:
            bias = buf(1, n)
            seq.append(f"  npu.dma.load {rng.choice(MATRICES)}[{const(rng.randint(0, n_x - 1))}, {const(rng.randint(0, n_x - n))}] to {bias} : memref<{n_x}x{n_x}xf32> to {ty(1, n)}")  # fmt: skip
            seq.append(f"  npu.eltwise bias_add {c}, {bias} : {ty(m, n)}, {ty(1, n)}")
        if rng.random() < 0.5:
            seq.append(f"  npu.eltwise relu {c} : {ty(m, n)}")
        seq.append(f"  npu.dma.store {c} to {rng.choice(MATRICES)}[{const(rng.randint(0, n_x - m))}, {const(rng.randint(0, n_x - n))}] : {ty(m, n)} to memref<{n_x}x{n_x}xf32>")  # fmt: skip
        sequences.append(seq)
    body = []
    while any(sequences):
        s = rng.choice([s for s in sequences if s])
        body.append(s.pop(0))
    head = [
        f"func.func @f(%x: memref<{n_x}x{n_x}xf32>, %y: memref<{n_x}x{n_x}xf32>, %o: memref<{n_x}x{n_x}xf32>) {{"
    ]
    head += [f"  %i{v} = arith.constant {v} : index" for v in sorted(idx)]
    return "\n".join(head + allocs + body + ["  return", "}"]) + "\n"  # fmt: skip


@pytest.mark.parametrize("seed", range(30))
def test_random_programs_with_overlapping_buffers_agree_op_by_op(seed, tmp_path):
    rng = random.Random(seed)
    text = random_program(rng, rng.randint(2, 16))
    nrng = np.random.default_rng(seed)
    x, y = nrng.normal(0, 1, (2, 40, 40)).astype(np.float32)
    _, rep = agree(text, [x, y], tmp_path, rtol=1e-3, atol=1e-3)
    assert rep["cycles"] > 0


def test_the_random_programs_have_hazards_to_find(tmp_path):
    """Guard: the generator makes programs where ops wait for each other, not only run side by
    side; otherwise agreeing on them would prove little."""
    waits = 0
    for seed in range(30):
        rng = random.Random(seed)
        text = random_program(rng, rng.randint(2, 16))
        x = np.zeros((40, 40), np.float32)
        _, rep = simulate(text, [x, x], tmp_path)
        by_engine: dict[str, int] = {}
        for o in rep["ops"]:
            free = by_engine.get(o["engine"], 0)
            waits += o["start"] > free
            by_engine[o["engine"]] = o["end"]
    assert waits > 20


# ---------------------------------------------------------------- what it refuses


def run_tool(text: str, tmp_path: Path, *extra: str) -> subprocess.CompletedProcess:
    prog = tmp_path / "p.mlir"
    prog.write_text(text)
    return subprocess.run(
        [str(SIM), str(prog), *extra], capture_output=True, text=True, check=False
    )


def test_it_refuses_a_program_that_was_not_planned(tmp_path):
    text = to_mlir(program(*WORKED, prefetch=False), *WORKED[:3])
    r = run_tool(text, tmp_path)
    assert r.returncode != 0 and "has no offset: run --npu-plan-sram" in r.stderr


def test_it_refuses_inputs_of_the_wrong_size_and_too_many(tmp_path):
    text = opt(
        to_mlir(program(*WORKED, prefetch=False), *WORKED[:3]), "--npu-plan-sram"
    )
    short = tmp_path / "short.bin"
    short.write_bytes(b"\0" * 100)
    r = run_tool(text, tmp_path, "--in", str(short))
    assert r.returncode != 0 and "does not hold exactly" in r.stderr
    r = run_tool(text, tmp_path, *["--in", str(short)] * 4)
    assert r.returncode != 0 and "more --in files than arguments" in r.stderr


def test_it_refuses_ops_it_does_not_know(tmp_path):
    text = (
        "func.func @f(%a: memref<4x4xf32>) {\n  %c = arith.constant 1 : index\n"
        "  %d = arith.addi %c, %c : index\n  return\n}\n"
    )
    r = run_tool(text, tmp_path)
    assert r.returncode != 0 and "does not know arith.addi" in r.stderr
