"""The correctness harness: compiled code against PyTorch eager, on named models.

Each case is a model with fixed weights. For every combination of front end (PyTorch, ONNX),
compiler configuration (how far the pipeline goes, and the tile budget) and input (random, zeros,
very large, all negative) the model is imported, compiled, run on the CPU, and compared with what
PyTorch computes for the same input. A result passes when it is within RTOL and ATOL of PyTorch's,
which is the closeness that f32 arithmetic in a different order allows (the compiled code sums in
tile order, PyTorch in its own).

    forge-verify                 every case, every combination
    forge-verify --quick         one input and the tile budgets that matter, for a fast check
    forge-verify --case conv-net
"""

import argparse
import sys
import tempfile
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import log
from .execute import ToolError, check_tools, compile_and_run
from .importer import import_module
from .onnx_importer import import_onnx

RTOL = ATOL = 1e-4


@dataclass(frozen=True)
class Case:
    name: str
    build: Callable[[], nn.Module]
    shape: tuple[int, ...]

    def make(self) -> nn.Module:
        """A new model. The weights are the same on every call: the seed is set before the layers
        are built (they draw their weights when they are constructed)."""
        torch.manual_seed(0)
        return self.build()


def _sequential(*layers: nn.Module) -> nn.Module:
    return nn.Sequential(*layers).eval()


# The sizes are small on purpose. The compile time of vectorized code grows with the volume of a
# tile (one vector op spans the whole tile, and a partial tile makes it masked and unrolled), so a
# 40 x 48 x 40 problem at the default tile budget takes 20 seconds. These stay under a second, and
# the small tile budget below still cuts them into tiles with partial edges.
CASES = [
    Case("toy-mlp", lambda: _sequential(nn.Linear(10, 32), nn.ReLU()), (8, 10)),
    Case(
        "two-layer-mlp",
        lambda: _sequential(nn.Linear(20, 24), nn.ReLU(), nn.Linear(24, 10)),
        (12, 20),
    ),
    Case(
        "conv-net",
        lambda: _sequential(
            nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 6, 3, stride=2)
        ),
        (1, 3, 8, 8),
    ),
    Case(
        "conv-net-batch-of-two",
        lambda: _sequential(
            nn.Conv2d(3, 4, 3, padding=1), nn.ReLU(), nn.Conv2d(4, 6, 3, stride=2)
        ),
        (2, 3, 8, 8),
    ),
]

# (how far the compiler goes, tile budget in bytes or None for the default). A small budget
# cuts even these small problems into several tiles, with partial ones at the edges.
CONFIGS: list[tuple[str, int | None]] = [
    ("lower", None),
    ("pipeline", None),
    ("tile", None),
    ("tile", 4096),
    ("vectorize", None),
    ("vectorize", 4096),
]
QUICK_CONFIGS = [("pipeline", None), ("tile", 4096), ("vectorize", 4096)]

FRONTENDS = ("torch", "onnx")


def make_inputs(shape: tuple[int, ...]) -> dict[str, np.ndarray]:
    """Inputs chosen to differ: ordinary, all zero, large (rounding errors grow with the values),
    and all negative (the activations land on one side of the ReLU)."""
    g = torch.Generator().manual_seed(1)
    random = torch.randn(*shape, generator=g)
    return {
        "random": random.numpy(),
        "zeros": np.zeros(shape, dtype=np.float32),
        "large": (random * 100).numpy(),
        "negative": (-random.abs() - 0.1).numpy(),
    }


def import_text(model: nn.Module, x: torch.Tensor, frontend: str) -> str:
    if frontend == "torch":
        return import_module(model, x)
    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        # the legacy exporter is used on purpose (see the importer tests)
        warnings.simplefilter("ignore", DeprecationWarning)
        path = Path(tmp) / "model.onnx"
        torch.onnx.export(model, (x,), str(path), dynamo=False, opset_version=17)
        return import_onnx(path)


@dataclass
class Row:
    case: str
    frontend: str
    level: str
    budget: int | None
    input: str
    tolerance_used: (
        float  # 1.0 is the limit: the largest |got - want| / (ATOL + RTOL * |want|)
    )
    ok: bool


def compare(got: list[np.ndarray], want: list[np.ndarray]) -> tuple[float, bool]:
    """(share of the tolerance used by the worst element, whether every output is within it).
    A different number of outputs, a different shape, or a NaN where PyTorch has none fails."""
    if len(got) != len(want) or any(
        g.shape != w.shape for g, w in zip(got, want, strict=True)
    ):
        return float("inf"), False
    used = [
        np.abs(g - w) / (ATOL + RTOL * np.abs(w))
        for g, w in zip(got, want, strict=True)
    ]
    worst = max((float(u.max()) for u in used), default=0.0)
    return (worst if np.isfinite(worst) else float("inf")), worst <= 1.0


def verify_case(case: Case, quick: bool = False) -> list[Row]:
    model = case.make()
    inputs = make_inputs(case.shape)
    if quick:
        inputs = {"random": inputs["random"], "large": inputs["large"]}
    expected = {}
    with torch.no_grad():
        for kind, x in inputs.items():
            out = model(torch.from_numpy(x))
            expected[kind] = (
                [out.numpy()]
                if isinstance(out, torch.Tensor)
                else [o.numpy() for o in out]
            )
    rows = []
    for frontend in FRONTENDS:
        text = import_text(model, torch.zeros(*case.shape), frontend)
        for level, budget in QUICK_CONFIGS if quick else CONFIGS:
            for kind, x in inputs.items():
                got = compile_and_run(text, x, level=level, budget=budget)
                used, ok = compare(got, expected[kind])
                (log.get("verify").info if ok else log.get("verify").error)(
                    "%s %s level=%s budget=%s input=%s used=%.3g ok=%s",
                    case.name,
                    frontend,
                    level,
                    budget,
                    kind,
                    used,
                    ok,
                )
                rows.append(Row(case.name, frontend, level, budget, kind, used, ok))
    return rows


def main(argv: list[str] | None = None) -> int:
    log.start("forge-verify", argv)
    parser = argparse.ArgumentParser(
        prog="forge-verify", description=__doc__.split("\n")[0]
    )
    parser.add_argument(
        "--case", choices=[c.name for c in CASES], help="one case (default: all)"
    )
    parser.add_argument(
        "--quick", action="store_true", help="fewer inputs and configurations"
    )
    args = parser.parse_args(argv)
    try:
        check_tools()
    except ToolError as e:
        print(f"forge-verify: {e}", file=sys.stderr)
        return 1

    failed = 0
    for case in CASES:
        if args.case and case.name != args.case:
            continue
        rows = verify_case(case, args.quick)
        bad = [r for r in rows if not r.ok]
        failed += len(bad)
        worst = max(r.tolerance_used for r in rows)
        print(
            f"{case.name:24s} {len(rows) - len(bad):3d}/{len(rows):3d} ok   worst error uses {worst:.1%} of the tolerance"
        )
        for r in bad:
            print(
                f"    FAIL {r.frontend} {r.level} budget={r.budget} input={r.input}: uses {r.tolerance_used:.3g}x the tolerance"
            )
    print(
        f"tolerance: rtol={RTOL}, atol={ATOL}"
        + ("" if not failed else f"   {failed} FAILED")
    )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
