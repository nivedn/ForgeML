"""Kernel latency on the CPU: matmul, fused linear and conv2d, untiled against tiled against
vectorized.

Each kernel is imported, compiled at four configurations, JIT-compiled by `forge-bench` (C++, built from
tools/forge-bench) and timed. Only the calls of the kernel are timed: not the import, the passes,
the LLVM lowering or the JIT. Before a time is reported, the result of the very code that was timed
is compared with PyTorch's (a sum of all its elements), so a fast wrong kernel is an error, not a
row of the table.

    forge-benchmark              every kernel
    forge-benchmark --quick      the smaller sizes
    forge-benchmark --kernel matmul

The columns are the levels of `forge-run`: untiled (`pipeline`: fused, planned, lowered to plain
loops), tiled (the tile loops), vectorized (each tile as vector ops), at the tile size the
compiler picks, and vectorized again with the smallest tiles (16 x 16 x 16). LLVM then optimizes
at -O3 whatever it is given (--llvm-opt changes that). One thread throughout.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn

from . import execute
from .execute import ToolError
from .importer import import_module

SMALL_TILES = 4096  # bytes: 16 x 16 x 16 tiles, the smallest the tile function makes
# The matmul and linear sizes are powers of two, so no tile is partial (a partial tile is masked
# and unrolled, and compiles for tens of seconds: docs/tiling-design.md). A convolution's K is
# Cin * 9, which is not a power of two, so its tiles are partial and its vectorized time suffers.
TIMEOUT_S = 180


class BenchError(RuntimeError):
    """The benchmark could not run, or the kernel it timed gave the wrong numbers."""


class MatMul(nn.Module):
    def __init__(self, n: int):
        super().__init__()
        self.w = nn.Parameter(
            torch.empty(n, n), requires_grad=False
        )  # drawn in _seeded

    def forward(self, x):
        return torch.mm(x, self.w)


@dataclass(frozen=True)
class Kernel:
    name: str
    build: Callable[[], nn.Module]
    shape: tuple[int, ...]
    flops: int  # multiply-adds count as two
    quick: bool = False


def _seeded(model: nn.Module) -> nn.Module:
    torch.manual_seed(0)
    for p in model.parameters():
        nn.init.normal_(p, std=0.1)
    return model.eval()


def _matmul(n: int, quick: bool = False) -> Kernel:
    return Kernel(
        f"matmul {n}x{n}x{n}", lambda: _seeded(MatMul(n)), (n, n), 2 * n**3, quick
    )


def _linear(n: int, quick: bool = False) -> Kernel:
    return Kernel(
        f"linear+bias+relu {n}x{n}x{n}",
        lambda: _seeded(nn.Sequential(nn.Linear(n, n), nn.ReLU())),
        (n, n),
        2 * n**3 + 2 * n**2,
        quick,
    )


def _conv(batch: int, cin: int, cout: int, size: int, quick: bool = False) -> Kernel:
    flops = (
        2 * batch * cout * size * size * cin * 9
    )  # 3 x 3, padding 1: the output is size x size
    how = "im2col + matmul" if batch == 1 else "direct"
    return Kernel(
        f"conv2d 3x3 {batch}x{cin}x{size}x{size} -> {cout} ({how})",
        lambda: _seeded(nn.Conv2d(cin, cout, 3, padding=1)),
        (batch, cin, size, size),
        flops,
        quick,
    )


KERNELS = [
    _matmul(64, True),
    _matmul(128, True),
    _matmul(256),
    _matmul(512),
    _linear(128, True),
    _linear(256),
    _linear(512),
    _conv(1, 16, 32, 16, True),
    _conv(1, 32, 64, 32),
    _conv(2, 16, 32, 16),
]


# Where fusion applies: a matmul followed by a bias and a ReLU, and a convolution that became one.
ABLATION_KERNELS = [
    k for k in KERNELS if k.name.startswith("linear") or "im2col" in k.name
]


def tool() -> Path:
    execute.check_tools()
    if execute.FORGE_BENCH is None or not execute.FORGE_BENCH.exists():
        raise ToolError(
            "forge-bench not found: run `just build`, or set FORGE_BENCH to its path"
        )
    return execute.FORGE_BENCH


def check_sums(result: dict, want: np.ndarray) -> None:
    """Raises BenchError unless the sums forge-bench computed over the result it timed agree with
    those of `want` (PyTorch's result, as float64). Two sums: the elements, and the elements times
    their position, which catches a result with the right numbers in the wrong places."""
    flat = want.reshape(-1)
    position = np.arange(1, flat.size + 1, dtype=np.float64)
    for key, expected, scale in (
        ("sum", flat.sum(), np.abs(flat).sum()),
        ("weighted_sum", (flat * position).sum(), np.abs(flat * position).sum()),
    ):
        if abs(result[key] - expected) > 1e-5 * scale + 1e-6:
            raise BenchError(
                f"wrong result: {key} {result[key]:.8g}, PyTorch gives {expected:.8g}"
            )


def run_bench(
    text: str,
    x: np.ndarray,
    level: str,
    flags: list[str],
    llvm_opt: int = 3,
    budget: int | None = None,
    fuse: bool = True,
) -> dict:
    """Compiles `text` at `level`, runs `forge-bench` on it with `flags` and returns its JSON."""
    bench = tool()
    kernel = execute.lower(text, level, budget, fuse=fuse)
    program = execute._driver(kernel, x, entry="run", sink="forge_sink")
    with tempfile.TemporaryDirectory() as tmp:
        llvm = Path(tmp) / "kernel.mlir"
        execute._run(
            [execute.MLIR_OPT, "-", *execute.LOWER_TO_LLVM, "-o", llvm], stdin=program
        )
        try:
            done = subprocess.run(
                [
                    bench,
                    llvm,
                    *flags,
                    f"--opt={llvm_opt}",
                    f"--lib={execute.RUNNER_LIBS_C}",
                ],
                capture_output=True,
                text=True,
                timeout=TIMEOUT_S,
                check=False,
            )
        except subprocess.TimeoutExpired as e:
            raise BenchError(f"forge-bench timed out after {TIMEOUT_S} s") from e
    if done.returncode != 0:
        raise BenchError(f"forge-bench failed:\n{done.stderr[:1500]}")
    return json.loads(done.stdout)


def measure(
    text: str,
    x: np.ndarray,
    want: np.ndarray,
    level: str,
    llvm_opt: int = 3,
    budget: int | None = None,
    fuse: bool = True,
) -> float:
    """Seconds per call of the kernel compiled at `level`: the best of several repetitions.
    Raises BenchError if the code it timed does not compute `want`, PyTorch's result as float64
    (see check_sums)."""
    result = run_bench(text, x, level, ["--check"], llvm_opt, budget, fuse)
    check_sums(result, want)
    return float(result["min_s"])


def heap(
    text: str,
    x: np.ndarray,
    level: str = "vectorize",
    budget: int | None = None,
    fuse: bool = True,
) -> dict[str, int]:
    """The heap use of one call of the compiled program, as counted by forge-bench: how many
    allocations it makes, the bytes allocated, the peak bytes alive at once, and the bytes still
    alive when it returns (a leak)."""
    result = run_bench(
        text, x, level, ["--memory", "--reps=1", "--min-time=0"], 3, budget, fuse
    )
    return {
        k: int(result[k])
        for k in ("allocations", "allocated_bytes", "peak_bytes", "leaked_bytes")
    }


def torch_time(model: nn.Module, x: torch.Tensor) -> float:
    """Seconds per call of PyTorch's own CPU implementation on one thread: the best of five."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.no_grad():
            model(x)
            start = time.perf_counter()
            model(x)
            calls = max(1, int(0.05 / max(time.perf_counter() - start, 1e-7)))
            best = float("inf")
            for _ in range(5):
                start = time.perf_counter()
                for _ in range(calls):
                    model(x)
                best = min(best, (time.perf_counter() - start) / calls)
        return best
    finally:
        torch.set_num_threads(threads)


class Config(NamedTuple):
    column: str
    level: str  # how far the compiler goes (execute.LEVELS)
    budget: int | None  # tile budget in bytes, None for the default
    fuse: bool = True


CONFIGS = [
    Config("untiled", "pipeline", None),
    Config("tiled", "tile", None),
    Config("vectorized", "vectorize", None),
    Config("vec, small tiles", "vectorize", SMALL_TILES),
]

# Fusion crossed with the other two steps, all at one tile size so only one thing changes at a time.
ABLATION = [
    Config("unfused", "pipeline", SMALL_TILES, False),
    Config("+tiling", "tile", SMALL_TILES, False),
    Config("+vectors", "vectorize", SMALL_TILES, False),
    Config("fused", "pipeline", SMALL_TILES),
    Config("+tiling ", "tile", SMALL_TILES),
    Config("+vectors ", "vectorize", SMALL_TILES),
]


@dataclass
class Row:
    kernel: str
    flops: int
    seconds: dict[str, float | str]  # column -> seconds, or the reason there is none
    torch_seconds: float

    def gflops(self, column: str) -> float | None:
        s = self.seconds[column]
        return self.flops / s / 1e9 if isinstance(s, float) else None


def run_kernel(
    kernel: Kernel, llvm_opt: int = 3, configs: list[Config] = CONFIGS
) -> Row:
    model = kernel.build()
    x = torch.randn(*kernel.shape, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        want = model(x).double().numpy()
    text = import_module(model, x)
    seconds: dict[str, float | str] = {}
    for column, level, budget, fuse in configs:
        try:
            seconds[column] = measure(
                text, x.numpy(), want, level, llvm_opt, budget, fuse
            )
        except BenchError as e:
            if "wrong result" in str(e):
                raise
            seconds[column] = "failed"
    return Row(kernel.name, kernel.flops, seconds, torch_time(model, x))


def format_table(rows: list[Row], configs: list[Config] = CONFIGS) -> str:
    columns = [c.column for c in configs]
    head = (
        f"{'kernel':52s}"
        + "".join(f"{c:>17s}" for c in columns)
        + f"{'best/first':>14s}{'PyTorch':>10s}"
    )
    lines = ["GFLOP/s (single thread; higher is better)", head, "-" * len(head)]
    for r in rows:
        cells = []
        for c in columns:
            g = r.gflops(c)
            cells.append(f"{g:17.2f}" if g is not None else f"{r.seconds[c]!s:>17s}")
        gains = [g for c in columns if (g := r.gflops(c)) is not None]
        base = r.gflops(columns[0])
        speedup = f"{max(gains) / base:13.1f}x" if base and gains else f"{'-':>14s}"
        lines.append(
            f"{r.kernel:52s}"
            + "".join(cells)
            + speedup
            + f"{r.flops / r.torch_seconds / 1e9:10.1f}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="forge-benchmark", description=__doc__.split("\n")[0]
    )
    parser.add_argument(
        "--kernel", help="only kernels whose name contains this (e.g. conv2d)"
    )
    parser.add_argument("--quick", action="store_true", help="only the smaller sizes")
    parser.add_argument("--llvm-opt", type=int, choices=range(4), default=3)
    parser.add_argument(
        "--ablation",
        action="store_true",
        help="fusion, tiling and vectorization one at a time, on the kernels fusion applies to",
    )
    args = parser.parse_args(argv)
    configs = ABLATION if args.ablation else CONFIGS
    try:
        tool()
        rows = []
        for kernel in ABLATION_KERNELS if args.ablation else KERNELS:
            if (args.quick and not kernel.quick) or (
                args.kernel and args.kernel not in kernel.name
            ):
                continue
            rows.append(run_kernel(kernel, args.llvm_opt, configs))
            print(
                format_table(rows[-1:], configs).splitlines()[-1],
                file=sys.stderr,
                flush=True,
            )
    except (ToolError, BenchError) as e:
        print(f"forge-benchmark: {e}", file=sys.stderr)
        return 1
    if not rows:
        print("forge-benchmark: no kernel matches", file=sys.stderr)
        return 1
    print(format_table(rows, configs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
