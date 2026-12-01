"""The simulated NPU, measured: the roofline of docs/npu-design.md reproduced from the C++
simulator, and PyTorch models compiled for it, run on it, checked against PyTorch and timed.

Every number comes from `forge-npu-sim` (T72), running programs the compiler wrote
(`--forge-npu-pipeline`): none is the Python reference's. The machine is invented (docs/
npu-design.md, D1): these are numbers about this compiler on that machine, not about any chip.

    forge-npu-benchmark              rewrites docs/data/npu-benchmark.json and docs/img/npu-roofline.svg
    forge-npu-benchmark --print      only prints the tables
"""

import argparse
import json
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import execute
from .execute import ToolError
from .importer import import_module
from .kv_charts import COLORS, _num, _svg, _text

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "docs" / "data" / "npu-benchmark.json"
CHART = ROOT / "docs" / "img" / "npu-roofline.svg"

# The machine of docs/npu-design.md D1 (a test compares these to npu_reference.NpuConfig).
PEAK_FLOPS_PER_CYCLE = 2 * 32 * 32  # a multiply-add is two FLOPs
DMA_BYTES_PER_CYCLE = 32
RIDGE = (
    PEAK_FLOPS_PER_CYCLE / DMA_BYTES_PER_CYCLE
)  # FLOP per DDR byte where the two bounds meet
CLOCK_HZ = 1e9

# The tile configurations of the roofline: the four of the design note, and four more.
ROOFLINE_SHAPE = (512, 512, 512)
ROOFLINE_TILES = [
    (32, 32, 32), (64, 64, 64), (128, 128, 32), (128, 128, 128),
    (256, 256, 32), (256, 256, 256), (512, 512, 32), (512, 512, 64),
]  # fmt: skip
ONE_BUFFER_FLAGS = [
    "--forge-fuse",
    "--forge-tile=budget=1048576 acc-budget=1048576 min-tile=32",
    "--convert-forge-to-npu",
    "--npu-plan-sram",
    "--npu-verify-sram",
]


# ------------------------------------------------------------------------------ running


def _sim() -> Path:
    if execute.FORGE_NPU_SIM is None or not execute.FORGE_NPU_SIM.exists():
        raise ToolError(
            "forge-npu-sim not found: run `just build`, or set FORGE_NPU_SIM"
        )
    return execute.FORGE_NPU_SIM


def simulate(
    program: str,
    inputs: list[np.ndarray],
    outputs: list[tuple[int, ...]],
    extra: tuple[str, ...] = (),
):
    """Runs an npu program on the simulator: (output arrays, the JSON report)."""
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        (directory / "p.mlir").write_text(program)
        args = [
            str(_sim()),
            str(directory / "p.mlir"),
            "--out-dir",
            str(directory),
            *extra,
        ]
        for i, x in enumerate(inputs):
            (directory / f"in{i}.bin").write_bytes(
                np.ascontiguousarray(x, dtype="<f4").tobytes()
            )
            args += ["--in", str(directory / f"in{i}.bin")]
        done = subprocess.run(args, capture_output=True, text=True, check=False)
        if done.returncode != 0:
            raise ToolError(f"forge-npu-sim failed:\n{done.stderr[:2000]}")
        outs = [
            np.frombuffer(
                (directory / f"out{i}.bin").read_bytes(), dtype="<f4"
            ).reshape(s)
            for i, s in enumerate(outputs)
        ]
        return outs, json.loads(done.stdout)


def matmul_text(
    m: int, n: int, k: int, tile: tuple[int, int, int] | None = None
) -> str:
    attr = (
        f" {{forge.tile = array<i64: {tile[0]}, {tile[1]}, {tile[2]}>}}" if tile else ""
    )
    return (
        f"func.func @main(%x: tensor<{m}x{k}xf32>, %y: tensor<{k}x{n}xf32>) -> tensor<{m}x{n}xf32> {{\n"
        f"  %0 = forge.matmul %x, %y{attr} : (tensor<{m}x{k}xf32>, tensor<{k}x{n}xf32>) -> tensor<{m}x{n}xf32>\n"
        f"  return %0 : tensor<{m}x{n}xf32>\n}}\n"
    )


def compile_npu(text: str, double_buffer: bool, tiled: bool = False) -> str:
    """forge text to a planned npu program: the pipeline, or (`double_buffer` False) the same
    passes without --npu-double-buffer. `tiled`: the ops already carry their forge.tile."""
    if double_buffer and not tiled:
        return execute.forge_opt(text, "--forge-npu-pipeline")
    flags = ONE_BUFFER_FLAGS[2:] if tiled else ONE_BUFFER_FLAGS
    if double_buffer:
        flags = [*flags[:1], "--npu-double-buffer", *flags[1:]]
    return execute.forge_opt(text, *flags)


# ------------------------------------------------------------------------------ the numbers


def ddr_bytes(m: int, n: int, k: int, tm: int, tn: int) -> int:
    """Bytes crossing the DDR bus for the output-stationary loop (docs/npu-design.md, D5)."""
    cdiv = lambda a, b: -(-a // b)
    return 4 * (m * k * cdiv(n, tn) + k * n * cdiv(m, tm) + m * n)


def classify(report: dict) -> dict:
    """What a run is limited by, from its own counters. The two lower bounds on cycles, ignoring
    latencies and padding: the FLOPs over the peak, and the bytes the bus carried over its rate."""
    flops = 2 * report["macs"]
    compute = flops / PEAK_FLOPS_PER_CYCLE
    dma = report["dma_burst_bytes"] / DMA_BYTES_PER_CYCLE
    cycles = report["cycles"]
    return {
        "flops": flops,
        "intensity": flops / report["dma_bytes"],
        "compute_cycles": compute,
        "dma_cycles": dma,
        "bound": "compute" if compute >= dma else "memory",
        "flops_per_cycle": flops / cycles,
        "efficiency": max(compute, dma) / cycles,  # 1.0 would be the roofline
        "seconds": cycles / CLOCK_HZ,
    }


def roofline_rows() -> list[dict]:
    m, n, k = ROOFLINE_SHAPE
    rng = np.random.default_rng(0)
    x, y = rng.normal(0, 1, (2, m, k)).astype(np.float32)
    rows = []
    for tile in ROOFLINE_TILES:
        for buffers in (1, 2):
            program = compile_npu(matmul_text(m, n, k, tile), buffers == 2, tiled=True)
            (c,), rep = simulate(program, [x, y], [(m, n)])
            np.testing.assert_allclose(c, x @ y, rtol=1e-3, atol=1e-3)
            expected = ddr_bytes(m, n, k, tile[0], tile[1])
            if rep["dma_bytes"] != expected:
                raise ToolError(
                    f"tile {tile}: {rep['dma_bytes']} DMA bytes, formula {expected}"
                )
            rows.append(
                {
                    "tile": list(tile), "buffers": buffers, "cycles": rep["cycles"],
                    "mxu_utilisation": rep["mxu_utilisation"], "sram_peak": rep["sram_peak"],
                    "dma_bytes": rep["dma_bytes"], "ops": len(rep["ops"]),
                    "busy": rep["busy"], **classify(rep),
                }
            )  # fmt: skip
    return rows


# ------------------------------------------------------------------------------ models


@dataclass(frozen=True)
class Model:
    name: str
    build: Callable[[], nn.Module]
    batches: tuple[int, ...]
    features: int


MODELS = [
    Model(
        "mnist-mlp",
        lambda: nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 10)),
        (1, 64),
        784,
    ),
    Model(
        "ffn-512",
        lambda: nn.Sequential(nn.Linear(512, 2048), nn.ReLU(), nn.Linear(2048, 512)),
        (8, 128),
        512,
    ),
    Model(
        "ffn-1024",
        lambda: nn.Sequential(nn.Linear(1024, 4096), nn.ReLU(), nn.Linear(4096, 1024)),
        (256,),
        1024,
    ),
]  # fmt: skip


def model_rows() -> list[dict]:
    rows = []
    for spec in MODELS:
        torch.manual_seed(0)
        model = spec.build().eval()
        for batch in spec.batches:
            x = torch.randn(
                batch, spec.features, generator=torch.Generator().manual_seed(batch)
            )
            text = import_module(model, x)
            want = model(x).detach().numpy()
            runs = {}
            for buffers in (1, 2):
                program = compile_npu(text, buffers == 2)
                (out,), rep = simulate(program, [x.numpy()], [want.shape])
                np.testing.assert_allclose(out, want, rtol=1e-3, atol=1e-3)
                runs[buffers] = rep
            rep = runs[2]
            layers = []
            for layer in rep["by_origin"]:
                as_run = {
                    "macs": layer["macs"], "dma_bytes": layer["dma_bytes"],
                    "dma_burst_bytes": layer["dma_burst_bytes"], "cycles": layer["end"] - layer["start"],
                }  # fmt: skip
                layers.append(
                    {
                        "op": layer["origin"], "span": layer["end"] - layer["start"],
                        "busy": layer["busy"], "macs": layer["macs"],
                        "dma_bytes": layer["dma_bytes"], "sram_hi": layer["sram_hi"],
                        **{
                            key: classify(as_run)[key]
                            for key in ("intensity", "bound")
                        },
                    }
                )  # fmt: skip
            rows.append(
                {
                    "model": spec.name, "batch": batch, "cycles": rep["cycles"],
                    "one_buffer_cycles": runs[1]["cycles"],
                    "mxu_utilisation": rep["mxu_utilisation"], "sram_peak": rep["sram_peak"],
                    "one_buffer_sram_peak": runs[1]["sram_peak"], "dma_bytes": rep["dma_bytes"],
                    "macs": rep["macs"], "ops": len(rep["ops"]), "busy": rep["busy"],
                    "layers": layers, **classify(rep),
                }
            )  # fmt: skip
    return rows


def collect() -> dict:
    return {
        "machine": {
            "peak_flops_per_cycle": PEAK_FLOPS_PER_CYCLE,
            "dma_bytes_per_cycle": DMA_BYTES_PER_CYCLE,
            "ridge": RIDGE,
            "clock_hz": CLOCK_HZ,
        },
        "roofline_shape": list(ROOFLINE_SHAPE),
        "roofline": roofline_rows(),
        "models": model_rows(),
    }


# ------------------------------------------------------------------------------ tables


def _tile(row: dict) -> str:
    return " x ".join(map(str, row["tile"]))


def roofline_table(data: dict) -> list[str]:
    """One row per tile: one buffer and two, as the compiler writes them, on the simulator."""
    by_tile: dict[tuple, dict[int, dict]] = {}
    for r in data["roofline"]:
        by_tile.setdefault(tuple(r["tile"]), {})[r["buffers"]] = r
    out = []
    for pair in by_tile.values():
        one, two = pair[1], pair[2]
        out.append(
            f"| {_tile(one)} | {two['sram_peak'] / 2**20:.2f} | {two['dma_bytes'] / 2**20:.2f} "
            f"| {two['intensity']:.1f} | {one['cycles']:,} | {two['cycles']:,} "
            f"| {two['mxu_utilisation'] * 100:.1f}% | {two['bound']} | {two['efficiency'] * 100:.0f}% |"
        )
    return out


def models_table(data: dict) -> list[str]:
    out = []
    for r in data["models"]:
        out.append(
            f"| {r['model']}, batch {r['batch']} | {r['macs']:,} | {r['dma_bytes']:,} "
            f"| {r['intensity']:.1f} | {r['one_buffer_cycles']:,} | {r['cycles']:,} "
            f"| {r['mxu_utilisation'] * 100:.1f}% | {r['sram_peak'] / 2**20:.2f} | {r['bound']} |"
        )
    return out


def layers_table(data: dict) -> list[str]:
    out = []
    for r in data["models"]:
        for i, layer in enumerate(r["layers"]):
            out.append(
                f"| {r['model']}, batch {r['batch']} | {layer['op']} | {layer['macs']:,} "
                f"| {layer['dma_bytes']:,} | {layer['intensity']:.1f} | {layer['busy']['mxu']:,} "
                f"| {layer['busy']['dma']:,} | {layer['bound']} |"
            )
    return out


# ------------------------------------------------------------------------------ chart


def roofline_chart(data: dict) -> str:
    """Achieved FLOP per cycle against FLOP per DDR byte, both on log axes, under the roof of the
    machine: 32 bytes per cycle of bus to the left of the ridge, 2,048 FLOP per cycle to the right."""
    import math

    width, height = 760, 460
    left, right, top, bottom = 70, 24, 50, 56
    x_lo, x_hi, y_lo, y_hi = 2, 4096, 32, 4096  # FLOP per byte, FLOP per cycle

    def px(v: float) -> float:
        return left + (math.log2(v) - math.log2(x_lo)) / (
            math.log2(x_hi) - math.log2(x_lo)
        ) * (width - left - right)

    def py(v: float) -> float:
        return (
            height
            - bottom
            - (math.log2(v) - math.log2(y_lo))
            / (math.log2(y_hi) - math.log2(y_lo))
            * (height - top - bottom)
        )

    body = [
        _text(
            left,
            24,
            "Simulated NPU: achieved FLOP per cycle against the roofline",
            "title",
        )
    ]
    for e in range(int(math.log2(x_lo)), int(math.log2(x_hi)) + 1, 2):
        body.append(
            f'<line class="grid" x1="{_num(px(2**e))}" y1="{top}" x2="{_num(px(2**e))}" y2="{height - bottom}"/>'
        )
        body.append(_text(px(2**e), height - bottom + 16, f"{2**e}", "muted", "middle"))
    for e in range(int(math.log2(y_lo)), int(math.log2(y_hi)) + 1):
        body.append(
            f'<line class="grid" x1="{left}" y1="{_num(py(2**e))}" x2="{width - right}" y2="{_num(py(2**e))}"/>'
        )
        body.append(_text(left - 8, py(2**e) + 4, f"{2**e}", "muted", "end"))
    body.append(
        _text(
            (left + width - right) / 2,
            height - 12,
            "FLOP per DDR byte (log scale)",
            "muted",
            "middle",
        )
    )
    body.append(
        f'<text x="16" y="{(top + height - bottom) / 2}" class="muted" text-anchor="middle" transform="rotate(-90 16 {(top + height - bottom) / 2})">FLOP per cycle (log scale)</text>'
    )
    ridge, peak = RIDGE, PEAK_FLOPS_PER_CYCLE
    roof = [(x_lo, DMA_BYTES_PER_CYCLE * x_lo), (ridge, peak), (x_hi, peak)]
    body.append(
        '<polyline fill="none" stroke="var(--fg)" stroke-width="2" points="'
        + " ".join(f"{_num(px(a))},{_num(py(b))}" for a, b in roof)
        + '"/>'
    )
    body.append(
        _text(
            px(ridge) + 6,
            py(peak) - 6,
            f"ridge {ridge:.0f} FLOP/byte, peak {peak} FLOP/cycle",
        )
    )
    for r in data["roofline"]:
        cx, cy = px(r["intensity"]), py(r["flops_per_cycle"])
        if r["buffers"] == 2:
            body.append(
                f'<circle cx="{_num(cx)}" cy="{_num(cy)}" r="5" fill="{COLORS["blue"]}"/>'
            )
            body.append(_text(cx + 7, cy - 6, _tile(r), "muted"))
        else:
            body.append(
                f'<circle cx="{_num(cx)}" cy="{_num(cy)}" r="5" fill="none" stroke="{COLORS["blue"]}" stroke-width="1.5"/>'
            )
    for r in data["models"]:
        cx, cy = px(r["intensity"]), py(r["flops_per_cycle"])
        body.append(
            f'<rect x="{_num(cx - 5)}" y="{_num(cy - 5)}" width="10" height="10" fill="{COLORS["orange"]}"/>'
        )
        body.append(_text(cx + 8, cy + 4, f"{r['model']} b{r['batch']}", "muted"))
    lx = width - 250
    body += [
        f'<circle cx="{lx}" cy="{top + 14}" r="5" fill="{COLORS["blue"]}"/>', _text(lx + 12, top + 18, "512^3 matmul, two buffers, by tile"),
        f'<circle cx="{lx}" cy="{top + 32}" r="5" fill="none" stroke="{COLORS["blue"]}" stroke-width="1.5"/>', _text(lx + 12, top + 36, "same, one buffer"),
        f'<rect x="{lx - 5}" y="{top + 45}" width="10" height="10" fill="{COLORS["orange"]}"/>', _text(lx + 12, top + 54, "compiled PyTorch models"),
    ]  # fmt: skip
    return _svg(
        width, height, "Simulated NPU roofline",
        "Each point is a program the compiler wrote, run on the simulator: achieved FLOP per cycle "
        "against FLOP per DDR byte, under the machine's roofline. Points to the left of the ridge "
        "are limited by the bus, to the right by the matrix unit.", body,
    )  # fmt: skip


# ------------------------------------------------------------------------------ command line


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="forge-npu-benchmark", description=__doc__.split("\n")[0]
    )
    parser.add_argument(
        "--print", action="store_true", help="print the tables, write nothing"
    )
    args = parser.parse_args(argv)
    try:
        data = collect()
    except (ToolError, AssertionError) as e:
        print(f"forge-npu-benchmark: {e}", file=sys.stderr)
        return 1
    for title, rows in (
        ("roofline", roofline_table(data)),
        ("models", models_table(data)),
        ("layers", layers_table(data)),
    ):
        print(f"\n{title}\n" + "\n".join(rows))
    if not args.print:
        DATA.write_text(json.dumps(data, indent=1) + "\n")
        CHART.write_text(roofline_chart(data))
        print(f"\nwrote {DATA.relative_to(ROOT)} and {CHART.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
