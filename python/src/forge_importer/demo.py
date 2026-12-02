"""`forge-demo`: one command that takes a model through the whole compiler and checks the result.

    forge-demo                    a two-layer MLP
    forge-demo --model convnet    two convolutions
    forge-demo --out demo-out     also write the IR of every stage to files
    forge-demo --full             print the whole IR of every stage (it is long)

Seven stages, each printed with the command that does it, so any of them can be repeated by hand:
import the PyTorch model, run the forge pass pipeline, lower to linalg, turn tiles into loops, turn
the ops of a tile into vector ops, lower to LLVM, run on the CPU and compare with PyTorch.
"""

import argparse
import re
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import execute, log
from .execute import ToolError
from .importer import import_module
from .verify import RTOL, compare

# 16 x 16 x 16 tiles (budget 4096) cut every matmul of both models into whole tiles, so the loops
# are visible and none is partial. They are also the fastest size on the CPU (docs/benchmark.md).
BUDGET = 4096
LINE = 100  # the width IR lines are cut to when excerpted


@dataclass(frozen=True)
class Demo:
    build: Callable[[], nn.Module]
    shape: tuple[int, ...]


def _sequential(*layers: nn.Module) -> nn.Module:
    return nn.Sequential(*layers).eval()


DEMOS = {
    "mlp": Demo(
        lambda: _sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 16)), (16, 32)
    ),
    "convnet": Demo(
        lambda: _sequential(
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, stride=2, padding=1),
        ),
        (1, 16, 8, 8),
    ),
}

OP_AT_LINE_START = re.compile(r"^\s*(?:%[\w#:, %]+ = )?([a-z_]+\.[a-z_0-9.]+)\b")
NOISE = {"forge.const", "arith.constant", "return", "func.return", "llvm.return"}


def body(text: str) -> str:
    """The IR without the resource trailer (the weights as hex)."""
    return text.split("\n{-#", 1)[0]


def op_counts(text: str) -> Counter[str]:
    counts: Counter[str] = Counter()
    for line in body(text).splitlines():
        if m := OP_AT_LINE_START.match(line):
            counts[m.group(1)] += 1
    return counts


def count_line(text: str, limit: int = 7) -> str:
    counts = op_counts(text)
    for noise in ("builtin.module", "func.func"):
        counts.pop(noise, None)
    shown = [f"{op} x{n}" for op, n in counts.most_common(limit)]
    more = len(counts) - limit
    return ", ".join(shown) + (f" (+{more} other kinds)" if more > 0 else "")


def excerpt(text: str, focus: tuple[str, ...] = (), n: int = 6) -> list[str]:
    """The first `n` operations whose name starts with one of `focus` (all but constants, if none
    is given), cut to LINE characters."""
    ops = [
        line.strip()
        for line in body(text).splitlines()
        if (m := OP_AT_LINE_START.match(line))
        and m.group(1) not in NOISE | {"func.func"}
        and (not focus or m.group(1).startswith(focus))
    ]
    shown = [(o if len(o) <= LINE else o[: LINE - 3] + "...") for o in ops[:n]]
    return shown + ([f"... {len(ops) - n} more"] if len(ops) > n else [])


def tiles(text: str) -> list[str]:
    return sorted(set(re.findall(r"forge\.tile = array<i64: ([\d, ]+)>", text)))


@dataclass
class Stage:
    title: str
    command: str
    text: str
    notes: list[str]
    focus: tuple[str, ...] = ()  # which operations the printed excerpt shows


def stages(demo: Demo, budget: int) -> tuple[list[Stage], nn.Module, np.ndarray]:
    """Runs the compiler stage by stage. The last Stage is the vectorized linalg-level IR."""
    torch.manual_seed(0)  # before the layers exist: they draw their weights when built
    model = demo.build()
    x = torch.randn(*demo.shape, generator=torch.Generator().manual_seed(1))
    flags = execute.flags_for(
        "vectorize", budget
    )  # pipeline, linalg, tiling, vectorization
    out: list[Stage] = []

    text = import_module(model, x)
    out.append(
        Stage(
            "Import the PyTorch model",
            "forge_importer.import_module(model, x)",
            text,
            [],
        )
    )
    titles = [
        "Pass pipeline: im2col, fuse, choose tiles, plan memory",
        "Lower forge to linalg, tensor and arith",
        "Tiles become scf.for loops",
        "Ops of a tile become vector ops",
    ]
    focus = [
        ("forge.",),
        ("linalg.",),
        ("scf.for", "linalg.matmul"),
        ("scf.for", "vector.contract"),
    ]
    for title, flag, shown in zip(titles, flags, focus, strict=True):
        text = execute.forge_opt(text, flag)
        out.append(Stage(title, f"forge-opt {flag}", text, [], shown))

    chosen = tiles(out[1].text)
    arena = re.search(r"forge\.arena_size = (\d+)", out[1].text)
    out[1].notes += [
        f"tile [Tm, Tn, Tk] of each matmul: {', '.join(f'[{t}]' for t in chosen)}"
    ]
    if arena:
        out[1].notes += [f"all intermediates share one arena of {arena.group(1)} bytes"]
    out[3].notes += [f"{out[3].text.count('scf.for')} loops in all"]
    out[4].notes += [
        f"{op_counts(out[4].text)['vector.contract']} vector.contract (one per tile op)"
    ]
    return out, model, x.numpy()


def main(argv: list[str] | None = None) -> int:
    log.start("forge-demo", argv)
    parser = argparse.ArgumentParser(
        prog="forge-demo", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--model", choices=sorted(DEMOS), default="mlp")
    parser.add_argument(
        "--budget", type=int, default=BUDGET, help="tile budget in bytes"
    )
    parser.add_argument(
        "--full", action="store_true", help="print the whole IR of every stage"
    )
    parser.add_argument(
        "--out", type=Path, help="directory to write the IR of every stage to"
    )
    args = parser.parse_args(argv)
    try:
        execute.check_tools()
        return run(args)
    except ToolError as e:
        print(f"forge-demo: {e}", file=sys.stderr)
        return 1


def _args(layer: nn.Module) -> str:
    if isinstance(layer, nn.Linear):
        return f"{layer.in_features} -> {layer.out_features}"
    if isinstance(layer, nn.Conv2d):
        k, st, pad = layer.kernel_size[0], layer.stride[0], layer.padding[0]
        return f"{layer.in_channels} -> {layer.out_channels}, k={k}, stride={st}, pad={pad}"
    return ""


def run(args: argparse.Namespace) -> int:
    demo = DEMOS[args.model]
    done, model, x = stages(demo, args.budget)
    total = len(done) + 2
    names = ["forge", "pipeline", "linalg", "loops", "vector"]

    layers = ", ".join(f"{type(m).__name__}({_args(m)})" for m in model)  # type: ignore[attr-defined]
    print(
        f"model: {args.model} = {layers}\ninput: {list(x.shape)} float32, seeded random\n"
    )
    for i, stage in enumerate(done, 1):
        print(f"[{i}/{total}] {stage.title}\n      $ {stage.command}")
        print(f"      ops: {count_line(stage.text)}")
        for note in stage.notes:
            print(f"      {note}")
        if args.full:
            print(body(stage.text))
        else:
            for line in excerpt(stage.text, stage.focus):
                print(f"        {line}")
        print()

    llvm = execute.to_llvm(done[-1].text)
    print(
        f"[{len(done) + 1}/{total}] Lower to the LLVM dialect (bufferize, lower vectors and loops)"
    )
    print(
        "      $ mlir-opt --one-shot-bufferize=bufferize-function-boundaries ... --reconcile-unrealized-casts"
    )
    print(f"      {len(llvm.splitlines())} lines; ops: {count_line(llvm, 5)}\n")

    (got,) = execute.execute(done[-1].text, x)
    with torch.no_grad():
        want = model(torch.from_numpy(x)).numpy()
    used, ok = compare([got], [want])
    print(
        f"[{total}/{total}] Run on the CPU (mlir-runner JIT) and compare with PyTorch eager"
    )
    print(f"      output {list(got.shape)}; first values")
    print(f"        forge   {np.array2string(got.reshape(-1)[:5], precision=5)}")
    print(f"        PyTorch {np.array2string(want.reshape(-1)[:5], precision=5)}")
    print(
        f"      worst element uses {used:.1%} of the tolerance (rtol = atol = {RTOL:g})"
    )
    print("      " + ("MATCH" if ok else "MISMATCH"))

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        files = [(f"{i}-{names[i - 1]}.mlir", s.text) for i, s in enumerate(done, 1)]
        for name, text in [*files, (f"{len(done) + 1}-llvm.mlir", llvm)]:
            (args.out / name).write_text(text)
        print(f"\nIR of every stage written to {args.out}/")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
