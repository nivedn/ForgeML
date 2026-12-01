"""--convert-forge-to-npu and --forge-npu-pipeline (T70), run on numbers.

A model goes through the compiler to an npu program; npu_interp.py executes that program on
numpy arrays in one 3 MiB SRAM array at the planned offsets, and npu_reference.py times it. So a
wrong tile loop, a wrong accumulate flag, a transpose not folded or two live buffers on the same
bytes all show up as wrong numbers, not as wrong text.
"""

import re
import subprocess

import numpy as np
import pytest
import torch
from npu_interp import execute, parse
from npu_programs import program
from npu_reference import NpuConfig, run, tiled_matmul
from torch import nn

from forge_importer import import_module
from forge_importer.execute import FORGE_OPT

CFG = NpuConfig()
pytestmark = pytest.mark.skipif(
    not (FORGE_OPT and FORGE_OPT.exists()), reason="forge-opt is not built"
)

# The passes of --forge-npu-pipeline one by one, with tile limits small enough to make many tiles.
SMALL_TILES = [
    "--forge-fuse",
    "--forge-tile=budget=8192 acc-budget=2048 min-tile=16",
    "--convert-forge-to-npu",
    "--npu-plan-sram",
    "--npu-verify-sram",
]


def opt(text: str, *flags: str, check: bool = True) -> subprocess.CompletedProcess:
    args = [str(FORGE_OPT)]
    for f in flags:
        args += f.split(" ") if "=" not in f else [f]
    return subprocess.run(args, input=text, capture_output=True, text=True, check=False)


def lowered(text: str, *flags: str) -> str:
    r = opt(text, *(flags or ["--forge-npu-pipeline"]))
    assert r.returncode == 0, r.stderr
    return r.stdout


def number(x: float) -> str:
    return f"{x:.9e}"


def dense(a: np.ndarray) -> str:
    def rec(v):
        return (
            number(v) if np.ndim(v) == 0 else "[" + ", ".join(rec(e) for e in v) + "]"
        )

    return f"dense<{rec(a.astype(np.float32))}>"


def mlp_text(m: int, layers: list[tuple[np.ndarray, np.ndarray, bool]]) -> str:
    """The text the importer writes for Linear (+ ReLU) layers, with these weights."""
    lines = [
        f"func.func @main(%x: tensor<{m}x{layers[0][0].shape[1]}xf32>) -> tensor<{m}x{layers[-1][0].shape[0]}xf32> {{"
    ]
    cur, k = "%x", layers[0][0].shape[1]
    for i, (w, b, relu) in enumerate(layers):
        n = w.shape[0]
        lines += [
            f"  %w{i} = forge.const {dense(w)} : tensor<{n}x{k}xf32>",
            f"  %b{i} = forge.const {dense(b)} : tensor<{n}xf32>",
            f"  %t{i} = forge.transpose %w{i} : (tensor<{n}x{k}xf32>) -> tensor<{k}x{n}xf32>",
            f"  %m{i} = forge.matmul {cur}, %t{i} : (tensor<{m}x{k}xf32>, tensor<{k}x{n}xf32>) -> tensor<{m}x{n}xf32>",
            f"  %a{i} = forge.add %m{i}, %b{i} : (tensor<{m}x{n}xf32>, tensor<{n}xf32>) -> tensor<{m}x{n}xf32>",
        ]
        cur = f"%a{i}"
        if relu:
            lines.append(f"  %r{i} = forge.relu %a{i} : tensor<{m}x{n}xf32>")
            cur = f"%r{i}"
        k = n
    lines += [f"  return {cur} : tensor<{m}x{k}xf32>", "}"]
    return "\n".join(lines) + "\n"


def numpy_mlp(x, layers):
    for w, b, relu in layers:
        x = x @ w.T + b
        x = np.maximum(x, 0) if relu else x
    return x


def random_layers(rng, dims, relus):
    return [
        (
            rng.normal(0, 0.5, (n, k)).astype(np.float32),
            rng.normal(0, 0.5, n).astype(np.float32),
            r,
        )
        for k, n, r in zip(dims[:-1], dims[1:], relus, strict=True)
    ]


# ---------------------------------------------------------------- numbers


MODELS = [  # (rows, dims, relu per layer)
    (10, [70, 33], [True]),
    (3, [5, 4, 5], [True, False]),
    (37, [50, 41, 17, 9], [True, True, False]),
    (1, [8, 8], [False]),
    (64, [64, 64], [True]),
]


@pytest.mark.parametrize("flags", [None, SMALL_TILES], ids=["npu-tiles", "small-tiles"])
@pytest.mark.parametrize("rows,dims,relus", MODELS)
def test_a_lowered_mlp_computes_what_numpy_computes(rows, dims, relus, flags):
    rng = np.random.default_rng(rows + sum(dims))
    layers = random_layers(rng, dims, relus)
    x = rng.normal(0, 1, (rows, dims[0])).astype(np.float32)
    text = lowered(mlp_text(rows, layers), *(flags or []))
    (out,), report = execute(parse(text), [x])
    np.testing.assert_allclose(out, numpy_mlp(x, layers), rtol=1e-4, atol=1e-4)
    assert report.cycles > 0 and report.sram_peak <= CFG.sram_bytes


def test_small_tiles_really_make_many_tiles():
    rng = np.random.default_rng(1)
    layers = random_layers(rng, [70, 33], [True])
    text = lowered(mlp_text(10, layers), *SMALL_TILES)
    assert text.count("npu.matmul_tile") > 4
    assert text.count("accumulate") >= 2  # a K walk of several steps


def test_no_transpose_and_no_forge_op_is_left():
    rng = np.random.default_rng(2)
    text = lowered(mlp_text(5, random_layers(rng, [6, 7], [True])))
    assert (
        not re.search(r"(^|= )forge\.", text, re.MULTILINE) and "tensor<" not in text
    )  # the origin tags say forge.
    # the weight was [7, 6]; the global holds its transpose [6, 7], computed at compile time
    assert "memref<6x7xf32>" in text


def test_the_folded_weight_is_the_transpose_of_the_data():
    rng = np.random.default_rng(3)
    layers = random_layers(rng, [6, 7], [False])
    prog = parse(lowered(mlp_text(5, layers)))
    shapes = {name: g.shape for name, g in prog.globals.items()}
    (name,) = [n for n, s in shapes.items() if s == (6, 7)]
    np.testing.assert_allclose(prog.globals[name], layers[0][0].T, rtol=1e-6)
    (bias,) = [g for g in prog.globals.values() if g.shape == (1, 7)]
    np.testing.assert_allclose(bias[0], layers[0][1], rtol=1e-6)


@pytest.mark.parametrize(
    "layers",
    [
        [nn.Linear(10, 7), nn.ReLU(), nn.Linear(7, 3)],
        [nn.Linear(33, 65), nn.ReLU(), nn.Linear(65, 20), nn.ReLU(), nn.Linear(20, 5)],
    ],
)
def test_a_pytorch_model_runs_on_the_npu_and_gives_pytorchs_answer(layers):
    """The importer's text (real weights as dense_resource), through the whole pipeline."""
    torch.manual_seed(0)
    model = nn.Sequential(*layers).eval()
    x = torch.randn(6, layers[0].in_features)
    text = lowered(import_module(model, x), *SMALL_TILES)
    (out,), _ = execute(parse(text), [x.numpy()])
    np.testing.assert_allclose(out, model(x).detach().numpy(), rtol=1e-4, atol=1e-4)


# ---------------------------------------------------------------- the program is the one of the design


def matmul_text(m: int, n: int, k: int) -> str:
    return (
        f"func.func @main(%x: tensor<{m}x{k}xf32>, %y: tensor<{k}x{n}xf32>) -> tensor<{m}x{n}xf32> {{\n"
        f"  %0 = forge.matmul %x, %y : (tensor<{m}x{k}xf32>, tensor<{k}x{n}xf32>) -> tensor<{m}x{n}xf32>\n"
        "  return %0 : tensor<%dx%dxf32>\n}\n" % (m, n)
    )


def structure(prog):
    """allocs, loads, matmul flags and stores of a lowered program, resolved to numbers."""
    consts = {op[1]: op[2] for op in prog.ops if op[0] == "const"}
    allocs = [op[2] for op in prog.ops if op[0] == "alloc"]
    loads = [(consts[op[2]], consts[op[3]]) for op in prog.ops if op[0] == "load"]
    mms = [op[4] for op in prog.ops if op[0] == "mm"]
    stores = [(consts[op[3]], consts[op[4]]) for op in prog.ops if op[0] == "store"]
    return allocs, loads, mms, stores


@pytest.mark.parametrize(
    "m,n,k,tile",
    [
        (64, 64, 128, (64, 64, 64)),
        (100, 70, 90, (32, 32, 32)),
        (10, 33, 7, (16, 16, 16)),
        (96, 64, 80, (32, 64, 16)),
    ],
)
def test_the_lowering_emits_the_program_of_the_generator(m, n, k, tile):
    text = (
        f"func.func @main(%x: tensor<{m}x{k}xf32>, %y: tensor<{k}x{n}xf32>) -> tensor<{m}x{n}xf32> {{\n"
        f"  %0 = forge.matmul %x, %y {{forge.tile = array<i64: {tile[0]}, {tile[1]}, {tile[2]}>}} "
        f": (tensor<{m}x{k}xf32>, tensor<{k}x{n}xf32>) -> tensor<{m}x{n}xf32>\n"
        f"  return %0 : tensor<{m}x{n}xf32>\n}}\n"
    )
    prog = parse(lowered(text, "--convert-forge-to-npu"))
    steps = program(m, n, k, *tile, prefetch=False)
    allocs, loads, mms, stores = structure(prog)
    assert allocs == [(s[2], s[3]) for s in steps if s[0] == "alloc"]
    # the generator loads A then B each step; so does the lowering
    assert loads == [(s[2], s[3]) for s in steps if s[0] == "load"]
    assert mms == [s[4] for s in steps if s[0] == "mm"]
    assert stores == [(s[2], s[3]) for s in steps if s[0] == "store"]


def test_the_512_cube_takes_the_cycles_and_the_sram_of_the_design_note():
    """The roofline row of docs/npu-design.md: 512 x 512 x 32 tile, one buffer."""
    text = (
        "func.func @main(%x: tensor<512x512xf32>, %y: tensor<512x512xf32>) -> tensor<512x512xf32> {\n"
        "  %0 = forge.matmul %x, %y : (tensor<512x512xf32>, tensor<512x512xf32>) -> tensor<512x512xf32>\n"
        "  return %0 : tensor<512x512xf32>\n}\n"
    )
    out = lowered(text, "--forge-tile=budget=1048576 acc-budget=1048576 min-tile=32",
                  "--convert-forge-to-npu", "--npu-plan-sram", "--npu-verify-sram")  # fmt: skip
    assert "forge.tile" not in out
    rng = np.random.default_rng(0)
    x, y = rng.normal(0, 1, (2, 512, 512)).astype(np.float32)
    (c,), report = execute(parse(out), [x, y])
    np.testing.assert_allclose(c, x @ y, rtol=1e-3, atol=1e-3)
    ref = run(CFG, tiled_matmul(CFG, 512, 512, 512, 512, 512, 32, buffers=1))
    assert report.cycles == ref.cycles == 233188
    assert report.sram_peak == ref.sram_peak == 1_179_648
    assert (report.dma_bytes, report.macs) == (ref.dma_bytes, 512**3)


# ---------------------------------------------------------------- what it refuses


def error_of(text: str, *flags: str) -> str:
    r = opt(
        text,
        *(flags or ["--convert-forge-to-npu"]),
        "--mlir-print-op-on-diagnostic=false",
    )
    assert r.returncode != 0, r.stdout
    return r.stderr


def test_it_refuses_what_the_npu_cannot_do_and_says_why():
    tile = "{forge.tile = array<i64: 16, 16, 16>}"
    base = "func.func @main(%x: tensor<8x8xf32>, %y: tensor<8x8xf32>) -> tensor<8x8xf32> {\nBODY\n}\n"
    mm = f"%0 = forge.matmul %x, %y {tile} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>"
    assert "no tile" in error_of(
        base.replace("BODY", mm.replace(tile, "") + "\nreturn %0 : tensor<8x8xf32>")
    )
    add = (
        "%1 = forge.add %0, %x : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>"
    )
    assert "run --forge-fuse" in error_of(
        base.replace("BODY", f"{mm}\n{add}\nreturn %1 : tensor<8x8xf32>")
    )
    tr = "%1 = forge.transpose %x : (tensor<8x8xf32>) -> tensor<8x8xf32>"
    mm2 = f"%2 = forge.matmul %x, %1 {tile} : (tensor<8x8xf32>, tensor<8x8xf32>) -> tensor<8x8xf32>"
    assert "no transposing DMA" in error_of(
        base.replace("BODY", f"{tr}\n{mm2}\nreturn %2 : tensor<8x8xf32>")
    )
    assert "returned twice" in error_of(
        "func.func @main(%x: tensor<8x8xf32>, %y: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {\n"
        f"{mm}\nreturn %0, %0 : tensor<8x8xf32>, tensor<8x8xf32>\n}}\n"
    )
    assert "must be the result of a matmul" in error_of(
        "func.func @main(%x: tensor<8x8xf32>) -> tensor<8x8xf32> {\nreturn %x : tensor<8x8xf32>\n}\n"
    )
    assert "must have rank 2" in error_of(
        "func.func @main(%x: tensor<2x8x8xf32>, %y: tensor<8x8xf32>) -> tensor<2x8x8xf32> {\n"
        f"%0 = forge.matmul %x, %y {tile} : (tensor<2x8x8xf32>, tensor<8x8xf32>) -> tensor<2x8x8xf32>\n"
        "return %0 : tensor<2x8x8xf32>\n}\n"
    )
    assert "bias must be a constant" in error_of(
        "func.func @main(%x: tensor<8x8xf32>, %y: tensor<8x8xf32>, %b: tensor<8xf32>) -> tensor<8x8xf32> {\n"
        f"%0 = forge.linear %x, %y, %b {tile} : (tensor<8x8xf32>, tensor<8x8xf32>, tensor<8xf32>) -> tensor<8x8xf32>\n"
        "return %0 : tensor<8x8xf32>\n}\n"
    )


def test_a_function_that_does_not_fit_the_sram_stops_at_the_planner():
    # tiles of 1024 x 1024 need 4 MiB for C alone
    text = (
        "func.func @main(%x: tensor<1024x1024xf32>, %y: tensor<1024x1024xf32>) -> tensor<1024x1024xf32> {\n"
        "  %0 = forge.matmul %x, %y {forge.tile = array<i64: 1024, 1024, 32>} : (tensor<1024x1024xf32>, tensor<1024x1024xf32>) -> tensor<1024x1024xf32>\n"
        "  return %0 : tensor<1024x1024xf32>\n}\n"
    )
    assert "the SRAM plan needs" in error_of(
        text, "--convert-forge-to-npu", "--npu-plan-sram"
    )


def test_the_pipeline_text_parses_and_names_its_passes():
    r = subprocess.run(
        [str(FORGE_OPT), "--help"], capture_output=True, text=True, check=False
    )
    assert re.search(r"--forge-npu-pipeline\s", r.stdout)
    assert re.search(r"--convert-forge-to-npu\s", r.stdout)


NPU_TILES = [
    "--forge-fuse",
    "--forge-tile=budget=1048576 acc-budget=1048576 min-tile=32",
    "--convert-forge-to-npu",
    "--npu-double-buffer",
    "--npu-plan-sram",
    "--npu-verify-sram",
]


@pytest.mark.parametrize("rows,dims,relus", MODELS[:3])
def test_the_pipeline_is_the_passes_with_the_limits_of_the_design_note(
    rows, dims, relus
):
    text = mlp_text(rows, random_layers(np.random.default_rng(4), dims, relus))
    assert lowered(text) == lowered(text, *NPU_TILES)


def test_two_results_are_two_output_arguments_in_order():
    rng = np.random.default_rng(6)
    text = (
        "func.func @main(%x: tensor<5x7xf32>, %y: tensor<7x3xf32>, %z: tensor<7x9xf32>)"
        " -> (tensor<5x9xf32>, tensor<5x3xf32>) {\n"
        "  %0 = forge.matmul %x, %y : (tensor<5x7xf32>, tensor<7x3xf32>) -> tensor<5x3xf32>\n"
        "  %1 = forge.matmul %x, %z : (tensor<5x7xf32>, tensor<7x9xf32>) -> tensor<5x9xf32>\n"
        "  return %1, %0 : tensor<5x9xf32>, tensor<5x3xf32>\n}\n"
    )
    x, y, z = (rng.normal(0, 1, s).astype(np.float32) for s in [(5, 7), (7, 3), (7, 9)])
    (a, b), _ = execute(
        parse(
            lowered(text, "--forge-tile", "--convert-forge-to-npu", "--npu-plan-sram")
        ),
        [x, y, z],
    )
    np.testing.assert_allclose(a, x @ z, rtol=1e-4, atol=1e-4)  # the first result: %1
    np.testing.assert_allclose(b, x @ y, rtol=1e-4, atol=1e-4)
