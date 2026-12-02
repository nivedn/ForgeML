"""Workloads for the KV-cache simulator (docs/kv-cache-design.md): a seeded generator, and the
reader and writer of the trace file the C++ simulator (`kv_sim`) consumes.

    forge-kv-workload --preset sharegpt --n 1000 --seed 1 -o sharegpt.trace
    build/kv_cache/kv_sim --trace sharegpt.trace --allocator paged

The generator is where all the randomness is: the simulator draws none, so the same trace always
gives the same run. Prompt and output lengths are log-normal with a given mean and shape `sigma`
(redrawn when `prompt + output` is over the maximum length, so the means come out a little lower
than asked). The presets use the means of the paper's datasets (Figure 11 of Kwon et al., SOSP
2023); the paper's histograms are not available, so `sigma` is an assumption.

The trace file format:

    # forge-kv-trace v1          the first line, exactly
    # id,arrival,prompt,output   other # lines and blank lines are ignored
    0,0,153,298                  id, the step it arrives at, prompt tokens, output tokens
"""

import argparse
import math
import random
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from . import log

TRACE_HEADER = "# forge-kv-trace v1"


@dataclass(frozen=True)
class TraceRequest:
    id: int
    arrival: int  # the step it arrives at
    prompt: int  # prompt tokens
    output: int  # tokens it generates


@dataclass(frozen=True)
class Preset:
    mean_prompt: float
    mean_output: float
    sigma: float


PRESETS = {
    "sharegpt": Preset(
        161.31, 337.99, 1.0
    ),  # means: paper, Figure 11; sigma is an assumption
    "alpaca": Preset(19.31, 58.45, 0.7),
}


class TraceError(ValueError):
    """A trace file that does not follow the format. The message starts with `line N:`."""


def generate(
    n: int,
    mean_prompt: float,
    mean_output: float,
    sigma: float,
    max_len: int,
    seed: int,
    rate: float | None = None,
) -> list[TraceRequest]:
    """`n` requests. With `rate` (requests per step) they arrive by a Poisson process, otherwise
    all at step 0. The lengths do not depend on the arrival process: arrivals have their own
    random stream, so the same seed gives the same lengths either way."""
    if n < 0 or max_len < 2 or sigma < 0 or mean_prompt <= 0 or mean_output <= 0:
        raise ValueError(
            "n must not be negative, max_len at least 2, the means positive"
        )
    if rate is not None and rate <= 0:
        raise ValueError("rate must be positive")
    lengths = random.Random(seed)

    def draw(mean: float) -> int:
        return max(
            1, round(lengths.lognormvariate(math.log(mean) - sigma**2 / 2, sigma))
        )

    pairs: list[tuple[int, int]] = []
    while len(pairs) < n:
        p, o = draw(mean_prompt), draw(mean_output)
        if p + o <= max_len:
            pairs.append((p, o))

    arrivals = [0] * n
    if rate is not None:
        gaps = random.Random(seed + 1_000_003)  # a stream of its own
        t = 0.0
        for i in range(n):
            t += gaps.expovariate(rate)
            arrivals[i] = int(t)
    return [TraceRequest(i, arrivals[i], p, o) for i, (p, o) in enumerate(pairs)]


def write_trace(
    out: TextIO, requests: Iterable[TraceRequest], comments: Iterable[str] = ()
) -> None:
    out.write(TRACE_HEADER + "\n")
    out.writelines(f"# {c}\n" for c in comments)
    out.write("# id,arrival,prompt,output\n")
    out.writelines(f"{r.id},{r.arrival},{r.prompt},{r.output}\n" for r in requests)


def read_trace(src: TextIO) -> list[TraceRequest]:
    """Reads a trace file. Raises TraceError on the first problem, with the same messages the C++
    reader gives."""
    requests: list[TraceRequest] = []
    seen: set[int] = set()
    header = False
    number = 0
    for number, raw in enumerate(src, start=1):
        raw = raw.rstrip("\n").rstrip("\r")
        if not header:
            if raw.strip() != TRACE_HEADER:
                raise TraceError(
                    f"line {number}: not a trace file: the first line must be '{TRACE_HEADER}'"
                )
            header = True
            continue
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        fields = [f.strip() for f in text.split(",")]
        where = f"line {number}: "
        if len(fields) != 4:
            raise TraceError(
                where
                + f"expected 4 fields (id,arrival,prompt,output), found {len(fields)}"
            )
        values = []
        for name, field in zip(
            ("id", "arrival", "prompt", "output"), fields, strict=True
        ):
            if not (field.isascii() and field.isdigit()) or len(field) > 18:
                raise TraceError(
                    where + f"{name} '{field}' is not a non-negative integer"
                )
            values.append(int(field))
        ident, arrival, prompt, output = values
        if prompt < 1:
            raise TraceError(where + "prompt must be at least 1")
        if output < 1:
            raise TraceError(where + "output must be at least 1")
        if ident in seen:
            raise TraceError(where + f"duplicate id {ident}")
        seen.add(ident)
        requests.append(TraceRequest(ident, arrival, prompt, output))
    if not header:
        raise TraceError("line 1: not a trace file: it is empty")
    return requests


def main(argv: list[str] | None = None) -> int:
    log.start("forge-kv-workload", argv)
    parser = argparse.ArgumentParser(
        prog="forge-kv-workload", description=__doc__.split("\n")[0]
    )
    parser.add_argument("--preset", choices=sorted(PRESETS), default="sharegpt")
    parser.add_argument("--n", type=int, default=1000, help="number of requests")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--max-len", type=int, default=2048, help="longest prompt + output"
    )
    parser.add_argument(
        "--rate",
        type=float,
        help="Poisson arrivals, requests per step (default: all at step 0)",
    )
    parser.add_argument("--prompt-mean", type=float, help="override the preset")
    parser.add_argument("--output-mean", type=float, help="override the preset")
    parser.add_argument("--sigma", type=float, help="override the preset")
    parser.add_argument(
        "-o", "--output", type=Path, help="file to write (default: standard output)"
    )
    args = parser.parse_args(argv)
    preset = PRESETS[args.preset]
    params = {
        "mean_prompt": args.prompt_mean or preset.mean_prompt,
        "mean_output": args.output_mean or preset.mean_output,
        "sigma": preset.sigma if args.sigma is None else args.sigma,
    }
    try:
        requests = generate(
            args.n, **params, max_len=args.max_len, seed=args.seed, rate=args.rate
        )
    except ValueError as e:
        print(f"forge-kv-workload: {e}", file=sys.stderr)
        return 2
    comments = [
        f"generator: forge-kv-workload, preset {args.preset}",
        f"n={args.n} seed={args.seed} max_len={args.max_len} "
        + " ".join(f"{k}={v}" for k, v in params.items())
        + (f" rate={args.rate}" if args.rate else " arrivals=all at step 0"),
    ]
    if args.output:
        with args.output.open("w") as f:
            write_trace(f, requests, comments)
    else:
        write_trace(sys.stdout, requests, comments)
    return 0


if __name__ == "__main__":
    sys.exit(main())
