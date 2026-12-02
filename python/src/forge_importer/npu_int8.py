"""INT8 against FP32 on the simulated NPU (T82).

The same PyTorch models, compiled twice for the NPU of docs/npu-design.md: as f32, and quantized
(per-channel int8 weights, activation scales from calibration) by `--forge-quantize`. Both run on
the C++ simulator. What is compared: cycles and DMA bytes (from the simulator), and accuracy (from
the outputs: against PyTorch's, and, for a classifier trained here on a synthetic task, against
the labels). The machine is invented and the data is synthetic: see docs/npu-int8.md.

    forge-npu-int8              rewrites docs/data/npu-int8.json and docs/img/npu-int8.svg
    forge-npu-int8 --print      only prints the tables
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import execute, log
from . import quantize as Q
from .execute import ToolError
from .importer import import_module
from .kv_charts import bars
from .npu_benchmark import MODELS, compile_npu, simulate

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "docs" / "data" / "npu-int8.json"
CHART = ROOT / "docs" / "img" / "npu-int8.svg"

SIGMA = 8.0  # noise of the synthetic task: about 89% for the float model
CALIBRATION_SIZES = [1, 4, 16, 64, 256, 1024]
CALIBRATION = (
    256  # the number of training samples the headline int8 numbers are calibrated on
)


def _summary(report: dict) -> dict:
    return {
        "cycles": report["cycles"],
        "dma_bytes": report["dma_bytes"],
        "mxu_busy": report["busy"]["mxu"],
        "vpu_busy": report["busy"]["vpu"],
        "sram_peak": report["sram_peak"],
        "mxu_utilisation": report["mxu_utilisation"],
    }


# ------------------------------------------------------------------------------ cycles and bytes


def perf_rows() -> list[dict]:
    rows = []
    for spec in MODELS:
        torch.manual_seed(0)
        model = spec.build().eval()
        assert isinstance(model, nn.Sequential)
        for batch in spec.batches:
            x = torch.randn(
                batch, spec.features, generator=torch.Generator().manual_seed(batch)
            )
            calib = [
                torch.randn(
                    64, spec.features, generator=torch.Generator().manual_seed(100 + i)
                )
                for i in range(4)
            ] + [x]
            scales = Q.calibrate(model, calib)
            text = import_module(model, x)
            want = model(x).detach().numpy()
            (f32_out,), f32 = simulate(
                compile_npu(text, True), [x.numpy()], [want.shape]
            )
            program = execute.forge_opt(
                Q.quantize(text, scales), "--forge-npu-pipeline"
            )
            (i8_out,), i8 = simulate(program, [x.numpy()], [want.shape])
            # the same program on a matrix unit that is no faster for int8 (--int8-k 1): what the
            # smaller bytes alone buy
            _, same_rate = simulate(program, [x.numpy()], [want.shape], ("--int8-k=1",))
            np.testing.assert_allclose(f32_out, want, rtol=1e-3, atol=1e-3)
            reference = Q.reference_mlp(Q.mlp_layers(model), x.numpy(), scales)
            if not np.array_equal(i8_out, reference):
                raise ToolError(
                    f"{spec.name} batch {batch}: the simulator is not the numpy reference"
                )
            err = np.abs(i8_out - want)
            rows.append(
                {
                    "model": spec.name,
                    "batch": batch,
                    "f32": _summary(f32),
                    "int8": _summary(i8),
                    "int8_same_rate": _summary(same_rate),
                    "speedup": f32["cycles"] / i8["cycles"],
                    "dma_ratio": i8["dma_bytes"] / f32["dma_bytes"],
                    "max_error": float(err.max()),
                    "mean_error": float(err.mean()),
                    "output_range": float(np.abs(want).max()),
                }
            )
    return rows


# ------------------------------------------------------------------------------ accuracy


def make_task(sigma: float = SIGMA, dim: int = 784, classes: int = 10):
    """Ten classes: a random prototype each, plus Gaussian noise. Synthetic, and said so."""
    protos = torch.randn(classes, dim, generator=torch.Generator().manual_seed(0))

    def draw(n: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        y = torch.randint(0, classes, (n,), generator=g)
        return protos[y] + sigma * torch.randn(n, dim, generator=g), y

    return draw(4000, 1), draw(4000, 2)


def train() -> tuple[nn.Sequential, tuple, tuple]:
    (xt, yt), (xe, ye) = make_task()
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(784, 256),
        nn.ReLU(),
        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Linear(128, 10),
    )
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(30):
        order = torch.randperm(len(xt), generator=torch.Generator().manual_seed(epoch))
        for i in range(0, len(xt), 128):
            idx = order[i : i + 128]
            optimiser.zero_grad()
            nn.functional.cross_entropy(model(xt[idx]), yt[idx]).backward()
            optimiser.step()
    return model.eval(), (xt, yt), (xe, ye)


def accuracy() -> dict:
    model, (xt, _), (xe, ye) = train()
    layers = Q.mlp_layers(model)
    with torch.no_grad():
        want = model(xe).numpy()
    float_pred = want.argmax(1)
    labels = ye.numpy()

    def int8(n: int) -> dict:
        scales = Q.calibrate(model, [xt[:n]])
        out = Q.reference_mlp(layers, xe.numpy(), scales)
        return {
            "calibration_samples": n,
            "accuracy": float((out.argmax(1) == labels).mean()),
            "agreement": float((out.argmax(1) == float_pred).mean()),
            "max_logit_error": float(np.abs(out - want).max()),
            "scales": scales,
        }

    sweep = [int8(n) for n in CALIBRATION_SIZES]
    headline = next(r for r in sweep if r["calibration_samples"] == CALIBRATION)

    # the NPU computes what the numpy reference does: a batch of the test set through the compiler
    batch = xe[:64]
    text = import_module(model, batch)
    program = execute.forge_opt(
        Q.quantize(text, headline["scales"]), "--forge-npu-pipeline"
    )
    (npu_out,), _ = simulate(program, [batch.numpy()], [(64, 10)])
    if not np.array_equal(
        npu_out, Q.reference_mlp(layers, batch.numpy(), headline["scales"])
    ):
        raise ToolError("the simulator is not the numpy reference on the test batch")
    return {
        "task": {
            "classes": 10,
            "features": 784,
            "noise": SIGMA,
            "train": len(xt),
            "test": len(xe),
        },
        "float_accuracy": float((float_pred == labels).mean()),
        "output_range": float(np.abs(want).max()),
        "int8": headline,
        "calibration": sweep,
        "simulator_checked_samples": 64,
    }


def collect() -> dict:
    return {
        "machine": {"mxu_int8_k": 2, "int8_bytes": 1},
        "perf": perf_rows(),
        "accuracy": accuracy(),
    }


# ------------------------------------------------------------------------------ tables


def perf_table(data: dict) -> list[str]:
    out = []
    for r in data["perf"]:
        f, i = r["f32"], r["int8"]
        out.append(
            f"| {r['model']}, batch {r['batch']} | {f['cycles']:,} | {i['cycles']:,} "
            f"| {r['speedup']:.2f}x | {f['dma_bytes']:,} | {i['dma_bytes']:,} "
            f"| {r['dma_ratio']:.2f} | {f['mxu_busy']:,} | {i['mxu_busy']:,} "
            f"| {f['vpu_busy']:,} | {i['vpu_busy']:,} |"
        )
    return out


def rate_table(data: dict) -> list[str]:
    """What the int8 speedup is made of: the bytes alone (a matrix unit no faster for int8), and
    with the rate chosen in D6 (two k steps a cycle)."""
    return [
        f"| {r['model']}, batch {r['batch']} | {r['f32']['cycles'] / r['int8_same_rate']['cycles']:.2f}x "
        f"| {r['speedup']:.2f}x |"
        for r in data["perf"]
    ]


def error_table(data: dict) -> list[str]:
    return [
        f"| {r['model']}, batch {r['batch']} | {r['max_error']:.4f} | {r['mean_error']:.5f} "
        f"| {r['output_range']:.3f} | {r['max_error'] / r['output_range'] * 100:.2f}% |"
        for r in data["perf"]
    ]


def accuracy_table(data: dict) -> list[str]:
    a = data["accuracy"]
    rows = [
        f"| float (PyTorch) | {a['float_accuracy'] * 100:.2f}% | | |",
    ]
    for r in a["calibration"]:
        mark = " (headline)" if r["calibration_samples"] == CALIBRATION else ""
        rows.append(
            f"| int8, calibrated on {r['calibration_samples']} sample"
            f"{'s' if r['calibration_samples'] != 1 else ''}{mark} | {r['accuracy'] * 100:.2f}% "
            f"| {r['agreement'] * 100:.2f}% | {r['max_logit_error']:.3f} |"
        )
    return rows


# ------------------------------------------------------------------------------ chart


def chart(data: dict) -> str:
    cycles, dma = [], []
    for r in data["perf"]:
        name = f"{r['model']} b{r['batch']}"
        cycles += [(f"{name} f32", r["f32"]["cycles"] / 1000, "blue"), (f"{name} int8", r["int8"]["cycles"] / 1000, "orange")]  # fmt: skip
        dma += [(f"{name} f32", r["f32"]["dma_bytes"] / 2**20, "blue"), (f"{name} int8", r["int8"]["dma_bytes"] / 2**20, "orange")]  # fmt: skip
    return bars(
        "Simulated NPU: f32 and int8, from the simulator",
        "Cycles in thousands and DMA bytes in MiB for each model, compiled as f32 (blue) and as "
        "int8 (orange), measured on the simulator. The machine is invented.",
        [("thousands of cycles", cycles), ("DMA MiB", dma)],
    )


# ------------------------------------------------------------------------------ command line


def main(argv: list[str] | None = None) -> int:
    log.start("forge-npu-int8", argv)
    parser = argparse.ArgumentParser(
        prog="forge-npu-int8", description=__doc__.split("\n")[0]
    )
    parser.add_argument(
        "--print", action="store_true", help="print the tables, write nothing"
    )
    args = parser.parse_args(argv)
    try:
        data = collect()
    except (ToolError, AssertionError) as e:
        print(f"forge-npu-int8: {e}", file=sys.stderr)
        return 1
    for title, rows in (
        ("cycles and bytes", perf_table(data)),
        ("speedup: bytes alone, and with the int8 rate", rate_table(data)),
        ("error against PyTorch", error_table(data)),
        ("accuracy", accuracy_table(data)),
    ):
        print(f"\n{title}\n" + "\n".join(rows))
    if not args.print:
        DATA.write_text(json.dumps(data, indent=1) + "\n")
        CHART.write_text(chart(data))
        print(f"\nwrote {DATA.relative_to(ROOT)} and {CHART.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
