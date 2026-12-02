"""T49 follow-up: why the fused kernel loses at decode batch sizes, and what wins instead.

    python -m bench.sweep_decode [--dtype f16] [--m 1 64]

For each (M, N, K) of a 7B-class layer, times cuBLAS (eager) and every combination of tile, warps,
stages and split-K below, in the same CUDA-graph, cycling-weight way as bench.run_linear, and keeps
the 5 fastest. Writes ../docs/data/gpu-decode-sweep-<device>-<dtype>.json. Minutes per shape: it
compiles a kernel per combination.
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import torch
import triton
from kernels import device
from kernels.fused_linear import (
    _fused_linear_kernel,
    fused_linear_splitk,
    reference,
)
from triton.runtime.errors import OutOfResources

from bench.logsetup import log
from bench.run_linear import DTYPES, device_name, slug
from bench.timing import cycling, seconds

LAYERS = [(4096, 4096), (11008, 4096), (4096, 11008)]  # N, K: q/o proj, up/gate, down
TILES_N = (32, 64, 128)
TILES_K = (64, 128, 256)
WARPS = (4, 8)
STAGES = (2, 3, 4)
SPLITS = (1, 2, 4, 8, 16)


def plain(x, w, b, relu, tile, warps, stages):
    """The one-kernel path, with warps and stages chosen (fused_linear's `config` has no room)."""
    m, k = x.shape
    n = w.shape[0]
    bm, bn, bk = tile
    y = torch.empty((m, n), device=x.device, dtype=x.dtype)
    _fused_linear_kernel[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
        x, w, b, y, m, n, k, triton.next_power_of_2(m), x.stride(0), x.stride(1), w.stride(0), w.stride(1),
        y.stride(0), y.stride(1), HAS_BIAS=True, RELU=relu, IEEE=x.dtype == torch.float32,
        BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk, num_warps=warps, num_stages=stages,
    )  # fmt: skip
    return y


def sweep(m: int, n: int, k: int, dev: str, dtype: torch.dtype) -> dict:
    g = torch.Generator().manual_seed(m + n + k)
    x = torch.randn(m, k, generator=g).to(dev, dtype)
    w = (torch.randn(n, k, generator=g) / k**0.5).to(dev, dtype)
    b = torch.randn(n, generator=g).to(dev, dtype)
    want = reference(x, w, b, True)
    call, copies = cycling(reference, x, w, b)
    eager = seconds(call, inner=copies)
    bm = (
        16 if m <= 16 else 64
    )  # tl.dot needs at least 16 rows; 64 covers the rest of decode
    found = []
    for bn, bk, warps, stages, split in itertools.product(
        TILES_N, TILES_K, WARPS, STAGES, SPLITS
    ):
        if split == 1:
            fn = lambda x, w, b, r, t=(bm, bn, bk), wp=warps, st=stages: plain(
                x, w, b, r, t, wp, st
            )
        else:
            fn = lambda x, w, b, r, t=(bm, bn, bk), wp=warps, st=stages, sp=split: (
                fused_linear_splitk(x, w, b, r, t, sp, wp, st)
            )
        try:
            torch.testing.assert_close(fn(x, w, b, True), want, rtol=3e-2, atol=3e-2)
            call, copies = cycling(fn, x, w, b)
            t = seconds(call, warmup=2, reps=7, inner=copies)
        except (OutOfResources, triton.CompilationError):
            continue  # this much shared memory per stage does not fit
        found.append(
            {
                "bn": bn,
                "bk": bk,
                "warps": warps,
                "stages": stages,
                "split": split,
                "seconds": t,
            }
        )
    found.sort(key=lambda r: r["seconds"])
    return {
        "m": m,
        "n": n,
        "k": k,
        "eager_seconds": eager,
        "best": found[:5],
        "tried": len(found),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bench.sweep_decode", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--dtype", choices=list(DTYPES), default="f16")
    parser.add_argument("--m", type=int, nargs="+", default=[1, 64])
    args = parser.parse_args(argv)
    log.start("bench.sweep_decode", argv)
    dev = device()
    name = device_name(dev)
    log.get("gpu").info("device=%s dtype=%s torch=%s", name, args.dtype, torch.__version__)
    results = []
    for m in args.m:
        for n, k in LAYERS:
            r = sweep(m, n, k, dev, DTYPES[args.dtype])
            results.append(r)
            top = r["best"][0]
            log.get("gpu").info(
                "sweep %dx%dx%d tried=%d best_us=%.1f eager_us=%.1f config=%s",
                m, n, k, r["tried"], top["seconds"] * 1e6, r["eager_seconds"] * 1e6,
                {c: top[c] for c in ("bn", "bk", "warps", "stages", "split")},
            )  # fmt: skip
            print(
                f"{m} x {n} x {k}: eager {r['eager_seconds'] * 1e6:.1f} us, best of {r['tried']} "
                f"{top['seconds'] * 1e6:.1f} us ({r['eager_seconds'] / top['seconds']:.2f}x) "
                f"bn={top['bn']} bk={top['bk']} warps={top['warps']} stages={top['stages']} split={top['split']}",
                flush=True,
            )
    out = (
        Path(__file__).resolve().parents[2]
        / "docs"
        / "data"
        / f"gpu-decode-sweep-{slug(name)}-{args.dtype}.json"
    )
    out.write_text(
        json.dumps(
            {
                "device": name,
                "dtype": args.dtype,
                "torch": torch.__version__,
                "results": results,
            },
            indent=1,
        )
        + "\n"
    )
    print(f"wrote {out.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
