"""The KV-cache benchmark (docs/kv-cache-benchmark.md): paged allocation against contiguous
allocation, run through the C++ simulator `kv_sim`.

    forge-kv-benchmark                  run everything (about a minute), write the results and charts
    forge-kv-benchmark --quick          a small run to look at, written nowhere

Four experiments:
  main        both datasets, every allocator, five seeds: memory, batch size, throughput
  sigma       ShareGPT-like lengths with the shape sigma from 0.5 to 1.5: how much the result
              depends on the one thing in the workload that is an assumption
  load        Poisson arrivals at a range of request rates: normalized latency, and the highest
              rate each allocator sustains (the paper's headline metric, section 6.2)
  block_size  the paged allocator with blocks of 1 to 256 slots: the waste of a sequence is
              (B - 1) / 2

The raw results are stored (docs/data/kv-cache-benchmark.json); the tables and the charts are
computed from them, so a test can require the document and the images to be exactly what the
results give.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

from . import kv_charts
from .kv_workload import PRESETS, generate, write_trace

CAPACITY = (
    15728  # token slots: OPT-13B on an A100 40GB, 12 GiB of KV cache (paper, Table 1)
)
MAX_LEN = 2048
BLOCK = 16
PHI = 256  # prompt-phase tokens that cost one decode iteration (an assumption: docs/kv-cache-design.md, D11)
THRESHOLD = 3.0  # decode iterations per token: 3 times what a request alone takes

ROOT = Path(__file__).resolve().parents[3]
RESULTS_PATH = ROOT / "docs" / "data" / "kv-cache-benchmark.json"
IMG_DIR = ROOT / "docs" / "img"

# name -> (label, chart colour). Names are kv_sim's allocators, except "paged-no-margin": the paged
# allocator with a watermark of 0 (it admits until the memory is full, and preempts more).
ALLOCATORS = {
    "contiguous-max": ("max, first fit", "vermillion"),
    "contiguous-pow2": ("pow2, first fit", "orange"),
    "contiguous-oracle": ("oracle, first fit", "purple"),
    "buddy-max": ("max, buddy", "vermillion"),
    "buddy-pow2": ("pow2, buddy", "orange"),
    "buddy-oracle": ("oracle, buddy", "sky"),
    "paged-no-margin": ("paged, no margin", "blue"),
    "paged": ("paged, 4% margin", "green"),
}
DATASETS = {"sharegpt": ("ShareGPT-like", 1000), "alpaca": ("Alpaca-like", 3000)}
MAIN_SEEDS = [1, 2, 3, 4, 5]
SIGMAS = [0.5, 0.75, 1.0, 1.25, 1.5]
SIGMA_SEEDS = [1, 2, 3]
SIGMA_ALLOCATORS = ["contiguous-max", "contiguous-oracle", "buddy-oracle", "paged"]
LOAD_RATES = [
    0.01,
    0.02,
    0.03,
    0.04,
    0.05,
    0.06,
    0.07,
    0.08,
    0.09,
    0.10,
    0.11,
    0.12,
    0.13,
    0.14,
]
LOAD_SEEDS = [1, 2]
LOAD_REQUESTS = 800
LOAD_ALLOCATORS = ["contiguous-max", "contiguous-oracle", "buddy-oracle", "paged"]
BLOCK_SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256]

# What the paper reports for OPT-13B on ShareGPT (Kwon et al., SOSP 2023): the requests batched
# together at 2 requests per second (Figure 13a), and how much higher a request rate vLLM sustains
# than Orca (Oracle) and Orca (Max) (section 6.2, ShareGPT, three model sizes).
PAPER_BATCH = {"max": 7.00, "pow2": 9.81, "oracle": 13.62, "paged": 30.42}
PAPER_RATE_VS_ORACLE = "1.7x to 2.7x"
PAPER_RATE_VS_MAX = "2.7x to 8x"


def find_sim() -> Path:
    candidates = [os.environ.get("KV_SIM"), ROOT / "build" / "kv_cache" / "kv_sim"]
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    raise FileNotFoundError(
        "kv_sim not found: run `just kvcache`, or set KV_SIM to its path"
    )


def simulate(
    sim: Path,
    trace: Path,
    allocator: str,
    capacity: int = CAPACITY,
    block_size: int = BLOCK,
) -> dict:
    """One run of kv_sim on a trace, as its JSON summary."""
    name, extra = (
        ("paged", ["--watermark", "0"])
        if allocator == "paged-no-margin"
        else (allocator, [])
    )
    command = [
        str(sim), "--trace", str(trace), "--allocator", name, "--capacity-tokens", str(capacity),
        "--block-size", str(block_size), "--max-len", str(MAX_LEN), "--phi", str(PHI), "--json", *extra,
    ]  # fmt: skip
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"kv_sim failed on {allocator}: {done.stderr.strip()}")
    return json.loads(done.stdout)


def _trace(directory: Path, name: str, **params) -> Path:
    path = directory / f"{name}.trace"
    with path.open("w") as f:
        write_trace(f, generate(max_len=MAX_LEN, **params))
    return path


MAIN_METRICS = {
    "batch": lambda j: j["mean_batch_saturated"],
    "steps": lambda j: j["steps"],
    "throughput": lambda j: j["throughput"],
    "token_states": lambda j: j["shares_saturated"]["token_states"],
    "reservation": lambda j: j["shares_saturated"]["reservation"],
    "internal": lambda j: j["shares_saturated"]["internal_fragmentation"],
    "unallocated": lambda j: j["shares_saturated"]["unallocated"],
    "stranded": lambda j: j["stranded_share_saturated"],
    "preemptions_per_request": lambda j: j["preemptions"] / j["requests"],
    "recomputed_tokens": lambda j: j["recomputed_tokens"],
    "unfilled_per_sequence": lambda j: j["unfilled_per_sequence_saturated"],
    "rejected": lambda j: j["rejected"],
}


def run_all(
    quick: bool = False, progress: Callable[[str], None] = lambda _: None
) -> dict:
    """Runs every experiment and returns the raw results (JSON-ready)."""
    sim = find_sim()
    main_seeds = MAIN_SEEDS[:1] if quick else MAIN_SEEDS
    sigma_seeds = SIGMA_SEEDS[:1] if quick else SIGMA_SEEDS
    load_rates = LOAD_RATES[1::2] if quick else LOAD_RATES
    load_seeds = LOAD_SEEDS[:1] if quick else LOAD_SEEDS
    results: dict = {
        "meta": {
            "capacity_tokens": CAPACITY, "max_len": MAX_LEN, "block_size": BLOCK, "phi": PHI,
            "latency_threshold": THRESHOLD, "load_requests": LOAD_REQUESTS,
            "presets": {k: [p.mean_prompt, p.mean_output, p.sigma] for k, p in PRESETS.items()},
        },
    }  # fmt: skip

    with (
        tempfile.TemporaryDirectory() as tmp,
        ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool,
    ):
        directory = Path(tmp)

        def submit(trace: Path, allocator: str, **kw):
            return pool.submit(simulate, sim, trace, allocator, **kw)

        progress("main")
        main: dict = {}
        for key, (_, n) in DATASETS.items():
            preset = PRESETS[key]
            futures: dict[tuple, Future] = {}
            for seed in main_seeds:
                trace = _trace(directory, f"main-{key}-{seed}", n=n, mean_prompt=preset.mean_prompt,
                               mean_output=preset.mean_output, sigma=preset.sigma, seed=seed)  # fmt: skip
                for a in ALLOCATORS:
                    futures[(a, seed)] = submit(trace, a)
            runs: dict[tuple, dict] = {k: f.result() for k, f in futures.items()}
            main[key] = {
                "n": n, "seeds": main_seeds,
                "allocators": {
                    a: {m: [fn(runs[(a, s)]) for s in main_seeds] for m, fn in MAIN_METRICS.items()}
                    for a in ALLOCATORS
                },
            }  # fmt: skip
        results["main"] = main

        progress("sigma")
        preset = PRESETS["sharegpt"]
        futures = {}
        for sigma in SIGMAS:
            for seed in sigma_seeds:
                trace = _trace(directory, f"sigma-{sigma}-{seed}", n=1000, mean_prompt=preset.mean_prompt,
                               mean_output=preset.mean_output, sigma=sigma, seed=seed)  # fmt: skip
                for a in SIGMA_ALLOCATORS:
                    futures[(a, sigma, seed)] = submit(trace, a)
        runs = {k: f.result() for k, f in futures.items()}
        results["sigma"] = {
            "sigmas": SIGMAS, "n": 1000, "seeds": sigma_seeds,
            "allocators": {
                a: {"batch": [[runs[(a, sg, s)]["mean_batch_saturated"] for s in sigma_seeds] for sg in SIGMAS]}
                for a in SIGMA_ALLOCATORS
            },
        }  # fmt: skip

        progress("load")
        futures = {}
        for rate in load_rates:
            for seed in load_seeds:
                trace = _trace(directory, f"load-{rate}-{seed}", n=LOAD_REQUESTS, mean_prompt=preset.mean_prompt,
                               mean_output=preset.mean_output, sigma=preset.sigma, seed=seed, rate=rate)  # fmt: skip
                for a in LOAD_ALLOCATORS:
                    futures[(a, rate, seed)] = submit(trace, a)
        runs = {k: f.result() for k, f in futures.items()}
        results["load"] = {
            "rates": load_rates, "n": LOAD_REQUESTS, "seeds": load_seeds,
            "allocators": {
                a: {
                    "latency_mean": [[runs[(a, r, s)]["normalized_latency_mean"] for s in load_seeds] for r in load_rates],
                    "latency_p95": [[runs[(a, r, s)]["normalized_latency_p95"] for s in load_seeds] for r in load_rates],
                }
                for a in LOAD_ALLOCATORS
            },
        }  # fmt: skip

        progress("block_size")
        trace = _trace(directory, "blocks", n=1000, mean_prompt=preset.mean_prompt,
                       mean_output=preset.mean_output, sigma=preset.sigma, seed=1)  # fmt: skip
        rows = []
        for b in BLOCK_SIZES:
            capacity = CAPACITY // b * b  # whole blocks
            j = simulate(sim, trace, "paged", capacity=capacity, block_size=b)
            rows.append({
                "block_size": b, "capacity_tokens": capacity, "batch": j["mean_batch_saturated"],
                "token_states": j["shares_saturated"]["token_states"],
                "unfilled_per_sequence": j["unfilled_per_sequence_saturated"],
            })  # fmt: skip
        results["block_size"] = {"n": 1000, "seed": 1, "rows": rows}
    return results


# ------------------------------------------------------------------ reading the results


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def sustained_rate(
    rates: list[float], latency: list[float], threshold: float = THRESHOLD
) -> float:
    """The request rate at which the latency crosses `threshold`, by linear interpolation between
    the last rate below it and the first above. The first rate if it is already over, and the last
    one if it never crosses."""
    if latency[0] > threshold:
        return rates[0]
    for i in range(1, len(rates)):
        if latency[i] > threshold:
            lo, hi = latency[i - 1], latency[i]
            return rates[i - 1] + (threshold - lo) / (hi - lo) * (
                rates[i] - rates[i - 1]
            )
    return rates[-1]


def sustained(results: dict) -> dict[str, float]:
    load = results["load"]
    return {
        a: sustained_rate(load["rates"], [mean(seeds) for seeds in d["latency_mean"]])
        for a, d in load["allocators"].items()
    }


def _pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def _batch_cell(values: list[float]) -> str:
    return f"{mean(values):.1f} ({min(values):.1f}-{max(values):.1f})"


def tables(results: dict) -> dict[str, list[str]]:
    """Markdown table rows, for the report and for the test that checks it."""
    out: dict[str, list[str]] = {}
    for key in DATASETS:
        rows = []
        for a, (label, _) in ALLOCATORS.items():
            m = results["main"][key]["allocators"][a]
            rows.append(
                f"| {label} | {_batch_cell(m['batch'])} | {mean(m['throughput']):.1f} | {_pct(mean(m['token_states']))} | "
                f"{_pct(mean(m['reservation']))} | {_pct(mean(m['internal']))} | {_pct(mean(m['unallocated']))} | "
                f"{_pct(mean(m['stranded']))} | {mean(m['preemptions_per_request']):.2f} |"
            )
        out[key] = rows

    sg = results["sigma"]
    rows = []
    for i, sigma in enumerate(sg["sigmas"]):
        b = {a: mean(d["batch"][i]) for a, d in sg["allocators"].items()}
        rows.append(
            f"| {sigma:g} | "
            + " | ".join(f"{b[a]:.1f}" for a in SIGMA_ALLOCATORS)
            + f" | {b['paged'] / b['contiguous-oracle']:.2f}x | {b['paged'] / b['contiguous-max']:.1f}x |"
        )
    out["sigma"] = rows

    load = results["load"]
    rows = []
    for i, rate in enumerate(load["rates"]):
        cells = []
        for a in LOAD_ALLOCATORS:
            v = mean(load["allocators"][a]["latency_mean"][i])
            cells.append(f">{100}" if v > 100 else f"{v:.2f}")
        rows.append(f"| {rate:g} | " + " | ".join(cells) + " |")
    out["load"] = rows
    rate = sustained(results)
    out["sustained"] = [
        "| sustained rate (requests per step) | "
        + " | ".join(f"{rate[a]:.3f}" for a in LOAD_ALLOCATORS)
        + " |",
        "| paged vs this allocator | "
        + " | ".join(f"{rate['paged'] / rate[a]:.1f}x" for a in LOAD_ALLOCATORS)
        + " |",
    ]

    rows = []
    for r in results["block_size"]["rows"]:
        b = r["block_size"]
        rows.append(
            f"| {b} | {r['batch']:.1f} | {_pct(r['token_states'])} | {r['unfilled_per_sequence']:.2f} | {(b - 1) / 2:.1f} |"
        )
    out["block_size"] = rows

    main = results["main"]["sharegpt"]["allocators"]
    rows = []
    for key, label in (("max", "max"), ("pow2", "pow2"), ("oracle", "oracle")):
        buddy, first = (
            mean(main[f"buddy-{key}"]["batch"]),
            mean(main[f"contiguous-{key}"]["batch"]),
        )
        rows.append(f"| {label} | {PAPER_BATCH[key]:.2f} | {buddy:.1f} | {first:.1f} |")
    rows.append(
        f"| paged | {PAPER_BATCH['paged']:.2f} | {mean(main['paged']['batch']):.1f} | {mean(main['paged']['batch']):.1f} |"
    )
    out["paper_batch"] = rows
    out["paper_rate"] = [
        f"| vs oracle | {PAPER_RATE_VS_ORACLE} | {rate['paged'] / rate['buddy-oracle']:.1f}x | {rate['paged'] / rate['contiguous-oracle']:.1f}x |",
        f"| vs max | {PAPER_RATE_VS_MAX} | {rate['paged'] / rate['contiguous-max']:.1f}x | {rate['paged'] / rate['contiguous-max']:.1f}x |",
    ]

    out["criteria"] = [
        f"| {s} | {detail} | {'pass' if ok else 'FAIL'} |"
        for s, ok, detail in criteria(results)
    ]
    return out


def headline(results: dict) -> list[str]:
    """The headline table of the write-up (docs/kv-cache-writeup.md): the paged allocator against
    the range of the six contiguous ones, as markdown rows."""
    contiguous = [a for a in ALLOCATORS if not a.startswith("paged")]
    main = results["main"]
    rate = sustained(results)

    def batch(key: str) -> tuple[float, float, float]:
        paged = mean(main[key]["allocators"]["paged"]["batch"])
        others = [mean(main[key]["allocators"][a]["batch"]) for a in contiguous]
        return paged, min(others), max(others)

    token = main["sharegpt"]["allocators"]
    tokens = [mean(token[a]["token_states"]) for a in contiguous]
    rows = [
        f"| Memory holding tokens, ShareGPT-like | {_pct(mean(token['paged']['token_states']))} | {_pct(min(tokens))} to {_pct(max(tokens))} | |"
    ]
    for key, name in (("sharegpt", "ShareGPT-like"), ("alpaca", "Alpaca-like")):
        paged, low, high = batch(key)
        rows.append(
            f"| Requests batched, {name} | {paged:.1f} | {low:.1f} to {high:.1f} | {paged / high:.1f}x to {paged / low:.1f}x |"
        )
    others = [rate[a] for a in LOAD_ALLOCATORS if a != "paged"]
    rows.append(
        f"| Request rate sustained (requests per step) | {rate['paged']:.3f} | {min(others):.3f} to {max(others):.3f} "
        f"| {rate['paged'] / max(others):.1f}x to {rate['paged'] / min(others):.1f}x |"
    )
    rows.append(
        f"| Slots wasted per sequence (B = 16) | {results['block_size']['rows'][BLOCK_SIZES.index(BLOCK)]['unfilled_per_sequence']:.1f} | up to a whole reservation | (B - 1) / 2 |"
    )
    margin, none = (
        main["sharegpt"]["allocators"]["paged"],
        main["sharegpt"]["allocators"]["paged-no-margin"],
    )
    rows.append(
        f"| Preemptions per request, ShareGPT-like | {mean(margin['preemptions_per_request']):.2f} "
        f"(no margin: {mean(none['preemptions_per_request']):.2f}) | none | |"
    )
    return rows


def criteria(results: dict) -> list[tuple[str, bool, str]]:
    """The acceptance criteria of the design (T42): each as (statement, holds, the numbers)."""
    out = []
    main = results["main"]
    for key, (name, _) in DATASETS.items():
        mx = main[key]["allocators"]["contiguous-max"]["batch"]
        expected = CAPACITY // MAX_LEN
        out.append((
            f"Max reservation batches exactly capacity // max length ({name})",
            all(b == expected for b in mx), f"{CAPACITY} // {MAX_LEN} = {expected}; measured {sorted(set(mx))}",
        ))  # fmt: skip
    for variant in ("paged-no-margin", "paged"):
        pg = main["sharegpt"]["allocators"][variant]["token_states"]
        out.append((
            f"Token states are above 95% on the ShareGPT-like trace ({ALLOCATORS[variant][0]})",
            all(t > 0.95 for t in pg), f"{_pct(min(pg))} to {_pct(max(pg))} over {len(pg)} seeds",
        ))  # fmt: skip
    for key, (name, _) in DATASETS.items():
        for variant in ("contiguous", "buddy"):
            batch = [
                mean(main[key]["allocators"][f"{variant}-{p}"]["batch"])
                for p in ("max", "pow2", "oracle")
            ]
            batch.append(mean(main[key]["allocators"]["paged"]["batch"]))
            out.append((
                f"Batch order max < pow2 < oracle < paged ({name}, {variant})",
                all(a < b for a, b in pairwise(batch)),
                " < ".join(f"{b:.1f}" for b in batch),
            ))  # fmt: skip
    worst = max(
        abs(r["unfilled_per_sequence"] - (r["block_size"] - 1) / 2)
        for r in results["block_size"]["rows"]
    )
    out.append((
        "Unfilled slots per sequence are within 0.5 of (B - 1) / 2 for every block size",
        worst <= 0.5, f"largest difference {worst:.2f} over B = {BLOCK_SIZES[0]} to {BLOCK_SIZES[-1]}",
    ))  # fmt: skip
    rate = sustained(results)
    out.append((
        "Paged sustains a higher request rate than every contiguous allocator",
        all(rate["paged"] > rate[a] for a in LOAD_ALLOCATORS if a != "paged"),
        ", ".join(f"{ALLOCATORS[a][0]} {rate[a]:.3f}" for a in LOAD_ALLOCATORS),
    ))  # fmt: skip
    return out


# ------------------------------------------------------------------ the charts

MEMORY_SEGMENTS = [
    ("token states", "green"),
    ("reserved for later", "sky"),
    ("internal fragmentation", "vermillion"),
    ("unallocated", "grey"),
]


def charts(results: dict) -> dict[str, str]:
    """The SVG charts, by file name."""
    out: dict[str, str] = {}
    panels = []
    for key, (name, _) in DATASETS.items():
        bars = []
        for a, (label, _) in ALLOCATORS.items():
            m = results["main"][key]["allocators"][a]
            bars.append(
                (
                    label,
                    [
                        mean(m[k])
                        for k in (
                            "token_states",
                            "reservation",
                            "internal",
                            "unallocated",
                        )
                    ],
                )
            )
        panels.append((name, bars))
    out["kv-memory-breakdown.svg"] = kv_charts.stacked_bars(
        "Where the KV-cache memory is, while it is full",
        "Stacked bars: the share of the KV-cache memory that holds token states, is reserved for tokens "
        "still to come, is internal fragmentation, or is unallocated, for each allocator, on two workloads.",
        panels, MEMORY_SEGMENTS,
    )  # fmt: skip

    bar_panels = []
    for key, (name, _) in DATASETS.items():
        items = [
            (label, mean(results["main"][key]["allocators"][a]["batch"]), colour)
            for a, (label, colour) in ALLOCATORS.items()
        ]
        bar_panels.append((name, items))
    out["kv-batch-size.svg"] = kv_charts.bars(
        "Requests batched together while the memory is full",
        "Bars: the mean number of requests running at once, for each allocator, on two workloads.",
        bar_panels,
    )  # fmt: skip

    load = results["load"]
    series = [
        (ALLOCATORS[a][0], ALLOCATORS[a][1], [(r, mean(v)) for r, v in zip(load["rates"], load["allocators"][a]["latency_mean"], strict=True)])
        for a in LOAD_ALLOCATORS
    ]  # fmt: skip
    out["kv-latency-vs-rate.svg"] = kv_charts.lines(
        "Latency as the request rate grows",
        "Lines: mean normalized latency, in decode iterations per output token, against the request "
        "rate in requests per step, for four allocators. Each rises steeply once its memory is full.",
        series, "request rate (requests per step)", "normalized latency (iterations per token)",
        y_max=10, reference=[(f"{THRESHOLD:g} = 3x a request alone", THRESHOLD)],
        x_ticks=[0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14], y_ticks=[0, 2, 4, 6, 8, 10],
    )  # fmt: skip

    sg = results["sigma"]
    series = [
        (ALLOCATORS[a][0], ALLOCATORS[a][1], [(s, mean(v)) for s, v in zip(sg["sigmas"], d["batch"], strict=True)])
        for a, d in sg["allocators"].items()
    ]  # fmt: skip
    top = max(y for _, _, pts in series for _, y in pts)
    out["kv-sigma.svg"] = kv_charts.lines(
        "How much the result depends on the spread of the lengths",
        "Lines: mean batch size against the shape sigma of the log-normal lengths, for four allocators. "
        "The order of the allocators does not change.",
        series, "sigma (larger: more spread between short and long requests)", "requests batched together",
        y_max=int(top / 10 + 1) * 10, x_ticks=sg["sigmas"], y_ticks=list(range(0, int(top / 10 + 1) * 10 + 1, 10)),
    )  # fmt: skip

    rows = results["block_size"]["rows"]
    out["kv-block-size.svg"] = kv_charts.lines(
        "Waste per sequence against block size",
        "Lines: the slots a sequence has allocated but not yet filled, measured and as (B - 1) / 2, "
        "against the block size on a logarithmic axis.",
        [
            ("(B - 1) / 2", "grey", [(r["block_size"], (r["block_size"] - 1) / 2) for r in rows], "dashed"),
            ("measured", "green", [(r["block_size"], r["unfilled_per_sequence"]) for r in rows]),
        ],
        "block size B (token slots, log scale)", "unfilled slots per sequence",
        y_max=140, log_x=True, x_ticks=[1, 2, 4, 8, 16, 32, 64, 128, 256], y_ticks=[0, 20, 40, 60, 80, 100, 120, 140],
    )  # fmt: skip
    return out


# ------------------------------------------------------------------ the command


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="forge-kv-benchmark", description=__doc__.split("\n")[0]
    )
    parser.add_argument(
        "--quick", action="store_true", help="one seed, half the rates; writes nothing"
    )
    parser.add_argument(
        "--results", type=Path, default=RESULTS_PATH, help="where the raw results go"
    )
    parser.add_argument(
        "--images", type=Path, default=IMG_DIR, help="where the charts go"
    )
    args = parser.parse_args(argv)
    try:
        results = run_all(
            args.quick,
            progress=lambda name: print(f"running {name} ...", file=sys.stderr),
        )
    except (FileNotFoundError, RuntimeError) as e:
        print(f"forge-kv-benchmark: {e}", file=sys.stderr)
        return 1
    for name, rows in tables(results).items():
        print(f"\n{name}")
        print("\n".join(rows))
    if args.quick:
        return 0
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, indent=1) + "\n")
    args.images.mkdir(parents=True, exist_ok=True)
    for name, svg in charts(results).items():
        (args.images / name).write_text(svg)
    print(
        f"\nwrote {args.results} and {len(charts(results))} charts to {args.images}",
        file=sys.stderr,
    )
    return 0 if all(ok for _, ok, _ in criteria(results)) else 1


if __name__ == "__main__":
    sys.exit(main())
