"""Peak memory with and without planning, and what fusion does to it.

For each model, three numbers come from the planner (`--forge-memory-plan` reports them):

    no reuse     every intermediate in its own buffer, all kept: the sum of their sizes
    lower bound  the most bytes alive at once: no allocator can use less
    arena        what the planner's offsets need: the size of the one shared buffer

and one is measured: the peak heap of the program that actually runs on the CPU, counted by
`forge-bench --memory`. That program does not use the planner's offsets (the lowering to LLVM
bufferizes on its own), so the two are different things, and the table keeps them apart.

    forge-memory                 every model
    forge-memory --case mlp-4    one
"""

import argparse
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

from . import execute
from .bench import BenchError, heap
from .execute import ToolError
from .importer import import_module

PLAN_REMARK = re.compile(r"arena (\d+) bytes \(no reuse (\d+), lower bound (\d+)\)")
SMALL_TILES = 4096  # the tile budget of the measured program: 16 x 16 x 16 tiles


@dataclass(frozen=True)
class Plan:
    arena: int
    no_reuse: int
    lower_bound: int


@dataclass(frozen=True)
class Case:
    name: str
    build: Callable[[], nn.Module]
    shape: tuple[int, ...]

    def make(self) -> nn.Module:
        torch.manual_seed(
            0
        )  # before the layers exist: they draw their weights when built
        return self.build()


def _seq(*layers: nn.Module) -> nn.Module:
    return nn.Sequential(*layers).eval()


def _convnet() -> nn.Module:
    return _seq(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1),
        nn.ReLU(),
        nn.Conv2d(32, 32, 3, padding=1),
    )


CASES = [
    Case(
        "mlp-2", lambda: _seq(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 16)), (16, 32)
    ),
    Case(
        "mlp-4",
        lambda: _seq(
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 10),
        ),
        (32, 64),
    ),
    Case("convnet-3", _convnet, (1, 3, 32, 32)),
    Case("convnet-3, batch of 2", _convnet, (2, 3, 32, 32)),
]


def forge_planned(text: str, fuse: bool = True, budget: int | None = None) -> str:
    """`text` after the forge-level passes (with or without fusion): the IR the planner annotated."""
    return execute.forge_opt(text, *execute.pipeline_flags(budget, fuse=fuse))


def plan(text: str, fuse: bool = True, budget: int | None = None) -> Plan:
    """The planner's numbers for `text`, with or without fusion before it."""
    execute.check_tools()
    assert execute.FORGE_OPT is not None  # check_tools raised otherwise
    flags = execute.pipeline_flags(budget, fuse=fuse)
    done = subprocess.run(
        [execute.FORGE_OPT, "-", *flags],
        input=text,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise ToolError(f"forge-opt failed:\n{done.stderr[:1500]}")
    found = PLAN_REMARK.search(done.stderr)
    if found is None:
        raise ToolError("forge-opt did not report an arena size")
    arena, no_reuse, lower = (int(g) for g in found.groups())
    return Plan(arena, no_reuse, lower)


def weight_copy_bytes(text: str) -> int:
    """The bytes of the planned values that are reshaped or transposed copies of constants.
    `nn.Linear` stores its weight as [out, in] and a convolution's weight is reshaped to a matrix,
    so every layer makes such a copy of its weight at run time (nothing folds them yet)."""
    derived = set(re.findall(r"^\s*(%\w+) = forge\.const", text, re.MULTILINE))
    total = 0
    for line in text.splitlines():
        m = re.match(
            r"\s*(%\w+) = forge\.(transpose|reshape) (%\w+)\b.*?forge\.size = (\d+)",
            line,
        )
        if m and m.group(3) in derived:
            derived.add(m.group(1))
            total += int(m.group(4))
    return total


@dataclass
class Row:
    case: str
    fused: Plan
    unfused: Plan
    peak_fused: int  # measured heap peak of the CPU program, bytes
    peak_unfused: int
    leaked: int
    weight_copies: int = (
        0  # bytes of the fused plan that are transposed copies of weights
    )


def measure_case(case: Case) -> Row:
    model = case.make()
    x = torch.randn(*case.shape, generator=torch.Generator().manual_seed(1))
    text = import_module(model, x)
    xs = x.numpy()
    fused = heap(text, xs, "vectorize", SMALL_TILES, fuse=True)
    unfused = heap(text, xs, "vectorize", SMALL_TILES, fuse=False)
    return Row(
        case.name,
        plan(text, fuse=True),
        plan(text, fuse=False),
        fused["peak_bytes"],
        unfused["peak_bytes"],
        fused["leaked_bytes"] + unfused["leaked_bytes"],
        weight_copy_bytes(forge_planned(text)),
    )


def kib(n: int) -> str:
    return f"{n / 1024:,.1f}"


def format_table(rows: list[Row]) -> str:
    head = (
        f"{'model':24s}{'no reuse':>10s}{'weight copies':>15s}{'lower bound':>13s}{'arena':>9s}"
        f"{'saved':>7s}{'CPU peak':>10s} |{'no reuse':>10s}{'arena':>9s}{'CPU peak':>10s}"
    )
    lines = [
        f"{'KiB':24s}{'fused':^64s} |{'unfused (no fusion)':^29s}",
        head,
        "-" * len(head),
    ]
    for r in rows:
        f, u = r.fused, r.unfused
        saved = f"-{1 - f.arena / f.no_reuse:.0%}" if f.no_reuse else "-"
        lines.append(
            f"{r.case:24s}{kib(f.no_reuse):>10s}{kib(r.weight_copies):>15s}"
            f"{kib(f.lower_bound):>13s}{kib(f.arena):>9s}{saved:>7s}{kib(r.peak_fused):>10s}"
            f" |{kib(u.no_reuse):>10s}{kib(u.arena):>9s}{kib(r.peak_unfused):>10s}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="forge-memory", description=__doc__.split("\n")[0]
    )
    parser.add_argument(
        "--case", choices=[c.name for c in CASES], help="one model (default: all)"
    )
    args = parser.parse_args(argv)
    try:
        execute.check_tools()
        rows = [measure_case(c) for c in CASES if not args.case or c.name == args.case]
    except (ToolError, BenchError) as e:
        print(f"forge-memory: {e}", file=sys.stderr)
        return 1
    print(format_table(rows))
    return 0 if all(r.leaked == 0 for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
