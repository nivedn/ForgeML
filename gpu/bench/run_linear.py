"""T49: eager PyTorch (linear, then relu) against the fused Triton kernel, on the GPU there is.

    python -m bench.run_linear --quick            five shapes, a minute
    python -m bench.run_linear                    the layers of a 7B-class model, at 5 batch sizes
    python -m bench.run_linear --profile          also a CUDA profile of the fused kernel

Writes ../docs/data/gpu-<device>.json and ../docs/img/gpu-roofline-<device>.svg, and prints the table.
"""

import argparse
import itertools
import json
import re
import subprocess
import sys
from pathlib import Path

import torch
from kernels import device
from kernels.fused_linear import fused_linear, reference

from bench import model
from bench.svg import roofline_svg
from bench.timing import measure_peaks, seconds

ROOT = Path(__file__).resolve().parents[2]
DTYPES = {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}


def device_name(dev: str) -> str:
    if dev == "cuda":
        return torch.cuda.get_device_name(0)
    brand = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"],
        capture_output=True,
        text=True,
        check=False,
    )
    return brand.stdout.strip() or "apple-gpu"


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _cycling(fn, x, ws, bs):
    """A call of `fn(x, w, b, True)` that takes the next weight of `ws` each time it is called."""
    turns = itertools.cycle(range(len(ws)))

    def call():
        i = next(turns)
        return fn(x, ws[i], bs[i], True)

    return call


def run(
    shapes, dev: str, dtype: torch.dtype
) -> tuple[dict, list[tuple[model.Point, model.Point]]]:
    peaks = measure_peaks(dev, dtype)
    element = torch.empty((), dtype=dtype).element_size()
    rows = []
    for m, n, k in shapes:
        g = torch.Generator().manual_seed(m + n + k)
        x = torch.randn(m, k, generator=g).to(dev, dtype)
        w = (torch.randn(n, k, generator=g) / k**0.5).to(dev, dtype)
        b = torch.randn(n, generator=g).to(dev, dtype)
        # the numbers are only worth timing if the kernel is right
        tol = (
            {"rtol": 1e-3, "atol": 1e-3}
            if dtype == torch.float32
            else {"rtol": 3e-2, "atol": 3e-2}
        )
        torch.testing.assert_close(
            fused_linear(x, w, b, True), reference(x, w, b, True), **tol
        )
        # Cycle through enough copies of the weight that none is still in the GPU's L2 cache when
        # it comes round again (the 4090 has 72 MB): otherwise a memory-bound shape times the cache.
        copies = max(2, min(64, -(-(192 * 2**20) // w.nbytes)))
        ws, bs = [w, *(w.clone() for _ in range(copies - 1))], [b] * copies
        eager = model.Point(
            "eager",
            m,
            n,
            k,
            seconds(_cycling(reference, x, ws, bs), inner=copies),
            model.eager_bytes(m, n, k, element),
        )
        fused = model.Point(
            "fused",
            m,
            n,
            k,
            seconds(_cycling(fused_linear, x, ws, bs), inner=copies),
            model.ideal_bytes(m, n, k, element),
        )
        rows.append((eager, fused))
        print(
            f"{m} x {n} x {k}: eager {eager.seconds * 1e6:.1f} us, fused {fused.seconds * 1e6:.1f} us",
            flush=True,
        )
    return peaks, rows


def profile(dev: str) -> None:
    """Which kernels run, and for how long: CUDA only (the PyTorch profiler has no Metal backend)."""
    if dev != "cuda":
        print("profiling needs CUDA: skipped")
        return
    x = torch.randn(512, 4096, device=dev)
    w = torch.randn(4096, 4096, device=dev) / 64
    b = torch.randn(4096, device=dev)
    fused_linear(x, w, b, True)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fused_linear(x, w, b, True)
        reference(x, w, b, True)
        torch.cuda.synchronize()
    print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=8))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bench.run_linear", description=__doc__.split("\n")[0]
    )
    parser.add_argument(
        "--quick", action="store_true", help="five shapes instead of fifteen"
    )
    parser.add_argument("--dtype", choices=list(DTYPES), default="f32")
    parser.add_argument(
        "--profile", action="store_true", help="also profile (CUDA only)"
    )
    args = parser.parse_args(argv)
    dev = device()
    name = device_name(dev)
    peaks, rows = run(
        model.SHAPES_QUICK if args.quick else model.SHAPES_LLM, dev, DTYPES[args.dtype]
    )
    print(f"\n{name}: bandwidth {peaks['bandwidth'] / 1e9:.0f} GB/s, matmul {peaks['flops'] / 1e12:.2f} TFLOP/s "
          f"(ridge {model.ridge(peaks['flops'], peaks['bandwidth']):.0f} FLOP/byte)")  # fmt: skip
    print(
        "| M x N x K | eager us | fused us | speedup | FLOP/byte | bound | fused GFLOP/s | of roof |"
    )
    print("|---|---:|---:|---:|---:|---|---:|---:|")
    print("\n".join(model.table(rows, peaks["flops"], peaks["bandwidth"])))
    tag = f"{slug(name)}-{args.dtype}"
    data = {
        "device": name, "dtype": args.dtype, "torch": torch.__version__, "peaks": peaks,
        "rows": [
            {"m": f.m, "n": f.n, "k": f.k, "eager_seconds": e.seconds, "fused_seconds": f.seconds,
             "eager_bytes": e.nbytes, "fused_bytes": f.nbytes}
            for e, f in rows
        ],
    }  # fmt: skip
    (ROOT / "docs" / "data").mkdir(exist_ok=True)
    (ROOT / "docs" / "img").mkdir(exist_ok=True)
    (ROOT / "docs" / "data" / f"gpu-{tag}.json").write_text(
        json.dumps(data, indent=1) + "\n"
    )
    points = [
        {"kernel": p.kernel, "intensity": p.intensity, "attained": p.attained}
        for pair in rows
        for p in pair
    ]
    svg = roofline_svg(
        f"linear + relu on {name} ({args.dtype})",
        peaks["flops"],
        peaks["bandwidth"],
        points,
    )
    (ROOT / "docs" / "img" / f"gpu-roofline-{tag}.svg").write_text(svg)
    print(f"\nwrote docs/data/gpu-{tag}.json and docs/img/gpu-roofline-{tag}.svg")
    if args.profile:
        profile(dev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
