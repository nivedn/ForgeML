"""T47: the Triton source that `forge-triton` emits from tiled forge IR computes what torch computes.

Each case writes a small forge function (a weight stored as [N, K], transposed, matmul, bias add, relu),
runs it through `forge-opt --forge-fuse --forge-tile` and `forge-triton`, and runs the generated module
in a subprocess against torch. With no GPU the subprocess uses Triton's interpreter (TRITON_INTERPRET=1,
on the CPU), so the emitted source is checked everywhere; on CUDA it runs for real.

Needs the C++ build (`just build`), so it skips without build/bin/forge-triton.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "build" / "bin"
pytestmark = pytest.mark.skipif(
    not (BIN / "forge-triton").exists(), reason="forge-triton is not built"
)

DRIVER = """
import importlib.util, sys, torch
spec = importlib.util.spec_from_file_location("gen", sys.argv[1])
m = importlib.util.module_from_spec(spec)
sys.modules["gen"] = m  # triton reads the source of a jit function through its module
spec.loader.exec_module(m)
dev = "cuda" if torch.cuda.is_available() else "cpu"
args = [a.to(dev) for a in torch.load(sys.argv[2])]
torch.save(m.main(*args).cpu(), sys.argv[3])
"""


# Compiles every kernel of a generated module to PTX for an sm_89 GPU, on any machine: Triton's NVIDIA
# compiler checks the types, the tl.dot shapes and the layouts, which its interpreter does not. ptxas is
# a Linux binary and not needed for the PTX, so the cubin step is replaced and the PTX version is given.
PTX_DRIVER = """
import importlib.util, sys, triton
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia import compiler as nv
from triton.compiler import ASTSource
nv.CUDABackend.make_cubin = lambda self, src, metadata, options, capability: src
spec = importlib.util.spec_from_file_location("gen", sys.argv[1])
m = importlib.util.module_from_spec(spec)
sys.modules["gen"] = m
spec.loader.exec_module(m)
ty, n = sys.argv[2], 0
for name, fn in vars(m).items():
    if name.startswith("forge_") and isinstance(fn, triton.runtime.JITFunction):
        sig = {p: f"*{ty}" for p in ("x_ptr", "w_ptr", "b_ptr", "y_ptr")}
        sig.update({p: "i32" for p in ("sxm", "sxk", "swk", "swn", "sb")})
        consts = {}
        if "matmul" in name:  # no bias: None for the pointer
            sig["b_ptr"], consts = "constexpr", {"b_ptr": None}
        k = triton.compile(
            ASTSource(fn=fn, signature=sig, constexprs=consts),
            target=GPUTarget("cuda", 89, 32), options={"ptx_version": 84},
        )
        assert "mma" in k.asm["ptx"] or "fma" in k.asm["ptx"], name
        n += 1
print(n)
"""


def forge_ir(lead, k, n, dtype, relu=True):
    """relu(x @ w.T + b): w is [n, k] and is transposed, as the importer does."""
    x = "x".join(map(str, [*lead, k]))
    out = "x".join(map(str, [*lead, n]))
    return f"""
func.func @main(%x: tensor<{x}x{dtype}>) -> tensor<{out}x{dtype}> {{
  %w = forge.const dense<0.0> : tensor<{n}x{k}x{dtype}>
  %b = forge.const dense<0.0> : tensor<{n}x{dtype}>
  %wt = forge.transpose %w : (tensor<{n}x{k}x{dtype}>) -> tensor<{k}x{n}x{dtype}>
  %y = forge.matmul %x, %wt : (tensor<{x}x{dtype}>, tensor<{k}x{n}x{dtype}>) -> tensor<{out}x{dtype}>
  %z = forge.add %y, %b : (tensor<{out}x{dtype}>, tensor<{n}x{dtype}>) -> tensor<{out}x{dtype}>
  {"%r = forge.relu %z : tensor<" + out + "x" + dtype + ">" if relu else "%r = forge.add %z, %b : (tensor<" + out + "x" + dtype + ">, tensor<" + str(n) + "x" + dtype + ">) -> tensor<" + out + "x" + dtype + ">"}
  return %r : tensor<{out}x{dtype}>
}}
"""


def generate(tmp_path, ir, opt_flags, fuse=True):
    src = tmp_path / "in.mlir"
    src.write_text(ir)
    flags = (["--forge-fuse"] if fuse else []) + opt_flags
    tiled = subprocess.run(
        [BIN / "forge-opt", src, *flags], capture_output=True, text=True, check=True
    ).stdout
    gen = subprocess.run(
        [BIN / "forge-triton", "-"],
        input=tiled,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    (tmp_path / "gen.py").write_text(gen)
    return gen


def run(tmp_path, ir, opt_flags, dtype, lead, k, n, relu=True, fuse=True):
    gen = generate(tmp_path, ir, opt_flags, fuse)
    torch.manual_seed(0)
    dt = {"f32": torch.float32, "f16": torch.float16}[dtype]
    x = torch.randn(*lead, k).to(dt)
    w = torch.randn(n, k).to(dt)
    b = torch.randn(n).to(dt)
    torch.save([x, w, b], tmp_path / "args.pt")
    env = dict(os.environ)
    if not torch.cuda.is_available():
        env["TRITON_INTERPRET"] = "1"
    subprocess.run(
        [sys.executable, "-c", DRIVER, tmp_path / "gen.py", tmp_path / "args.pt", tmp_path / "out.pt"],
        env=env, check=True, capture_output=True, text=True,
    )  # fmt: skip
    got = torch.load(tmp_path / "out.pt")
    want = x.float() @ w.float().T + b.float()
    want = torch.relu(want) if relu else want + b.float()
    tol = 1e-4 if dtype == "f32" else 2e-2
    assert got.shape == want.shape and got.dtype == dt
    torch.testing.assert_close(got.float(), want, rtol=tol, atol=tol)
    return gen


# (lead dims, K, N, dtype, tile options): the second group makes the tile smaller than the problem
CASES = [
    (
        [8],
        10,
        16,
        "f32",
        "",
    ),  # the importer's two-layer model, whole problem in one tile
    ([100], 50, 70, "f32", "budget=8192 acc-budget=4096"),  # ragged edges, two K steps
    (
        [100],
        50,
        70,
        "f32",
        "budget=4096 acc-budget=4096",
    ),  # tile [16, 16, 16], four K steps
    ([1], 40, 24, "f32", ""),  # one row, raised to the 16 tl.dot needs
    ([64], 80, 96, "f16", ""),
    ([70], 64, 50, "f16", "budget=8192 acc-budget=4096"),
    ([4, 8], 10, 16, "f32", ""),  # a rank-3 input: the leading dimensions fold into M
]


@pytest.mark.parametrize("lead,k,n,dtype,tile", CASES)
def test_generated_kernel_matches_torch(tmp_path, lead, k, n, dtype, tile):
    flags = [f"--forge-tile={tile}"] if tile else ["--forge-tile"]
    run(tmp_path, forge_ir(lead, k, n, dtype), flags, dtype, lead, k, n)


def test_without_relu_and_unfused(tmp_path):
    """A matmul with no bias (the add and relu stay torch ops) and a linear without relu."""
    ir = forge_ir([20], 40, 24, "f32", relu=False)
    run(tmp_path, ir, ["--forge-tile"], "f32", [20], 40, 24, relu=False)
    gen = run(
        tmp_path, ir, ["--forge-tile"], "f32", [20], 40, 24, relu=False, fuse=False
    )
    assert "forge_matmul_0" in gen and "forge_linear" not in gen


@pytest.mark.skipif(
    torch.cuda.is_available(),
    reason="on CUDA the kernels are compiled by the runs above",
)
@pytest.mark.parametrize("lead,k,n,dtype,tile", CASES)
def test_generated_kernel_lowers_to_ptx(tmp_path, lead, k, n, dtype, tile):
    flags = [f"--forge-tile={tile}"] if tile else ["--forge-tile"]
    generate(tmp_path, forge_ir(lead, k, n, dtype), flags)
    env = dict(os.environ, TRITON_MOCK_PTX_VERSION="12.4")
    out = subprocess.run(
        [sys.executable, "-c", PTX_DRIVER, tmp_path / "gen.py", {"f32": "fp32", "f16": "fp16"}[dtype]],
        env=env, capture_output=True, text=True, check=False,
    )  # fmt: skip
    if "nvidia" in out.stderr and "ModuleNotFoundError" in out.stderr:
        pytest.skip("this Triton build has no NVIDIA backend")
    assert out.returncode == 0, out.stderr[-1500:]
    assert int(out.stdout) == 1


@pytest.mark.skipif(
    torch.cuda.is_available(),
    reason="on CUDA the kernels are compiled by the runs above",
)
def test_matmul_lowers_to_ptx(tmp_path):
    ir = forge_ir([20], 40, 24, "f32", relu=False)
    gen = generate(tmp_path, ir, ["--forge-tile"], fuse=False)
    assert "forge_matmul_0" in gen
    out = subprocess.run(
        [sys.executable, "-c", PTX_DRIVER, tmp_path / "gen.py", "fp32"],
        env=dict(os.environ, TRITON_MOCK_PTX_VERSION="12.4"), capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert out.returncode == 0, out.stderr[-1500:]
