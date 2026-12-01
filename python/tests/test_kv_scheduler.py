"""The C++ simulator (standalone/kv_cache/kv_sim) against the reference model of the design.

`kv_sim` reads a trace file and runs the scheduler on an allocator. Here the same run is made with
the Python reference, and the two must agree exactly: every step (the batch, the four memory
categories, the stranded slots, the prompt-phase tokens, the events) and every total, for the
paged allocator and the three contiguous baselines. The traces are real trace files, so the file
format and the command line are part of what is compared.

Skipped when kv_sim is not built: `just kvcache`.
"""

import json
import os
import random
import subprocess
from pathlib import Path

import pytest
from kv_reference import (
    BuddyAllocator,
    ContiguousAllocator,
    PagedAllocator,
    Request,
    Result,
    simulate,
    workload,
)

from forge_importer.kv_workload import TraceRequest, generate, write_trace

ROOT = Path(__file__).resolve().parents[2]
KV_SIM = Path(os.environ.get("KV_SIM", ROOT / "build" / "kv_cache" / "kv_sim"))
pytestmark = pytest.mark.skipif(not KV_SIM.exists(), reason="run `just kvcache` first")

Spec = tuple  # ("paged", blocks, block_size, watermark) or ("contiguous", capacity, policy)
STEP_HEADER = "step,batch,filled,reserved,internal,unallocated,external,saturated,prefill,events\n"


def make_reference(spec: Spec, max_len: int):
    if spec[0] == "paged":
        return PagedAllocator(spec[1], spec[2], spec[3])
    if spec[0] == "buddy":
        return BuddyAllocator(spec[1], spec[2], max_len)
    return ContiguousAllocator(spec[1], spec[2], max_len)


def options(spec: Spec, max_len: int) -> list[str]:
    if spec[0] == "paged":
        _, blocks, block_size, watermark = spec
        return [
            "--allocator", "paged", "--capacity-tokens", str(blocks * block_size),
            "--block-size", str(block_size), "--watermark", str(watermark),
            "--max-len", str(max_len),
        ]  # fmt: skip
    kind, capacity, policy = spec  # "contiguous" (first fit) or "buddy"
    return [
        "--allocator",
        f"{kind}-{policy}",
        "--capacity-tokens",
        str(capacity),
        "--max-len",
        str(max_len),
    ]


def write(path: Path, reqs: list[Request]) -> Path:
    with path.open("w") as f:
        write_trace(
            f, [TraceRequest(r.id, r.arrival, r.prompt, r.output) for r in reqs]
        )
    return path


def steps_csv(res: Result) -> str:
    """The reference's per-step table, in the CSV that kv_sim writes."""
    rows = [STEP_HEADER]
    for events, batch, (
        filled,
        reserved,
        internal,
        free,
    ), external, sat, prefill in zip(
        res.events,
        res.batch,
        res.breakdown,
        res.external,
        res.saturated,
        res.prefill,
        strict=True,
    ):
        rows.append(
            f"{len(rows) - 1},{batch},{filled},{reserved},{internal},{free},{external},{int(sat)},"
            f"{prefill},{';'.join(events) or '-'}\n"
        )
    return "".join(rows)


REQUEST_HEADER = "id,arrival,prompt,output,first_admit,finish,preemptions,rejected\n"


def requests_csv(res: Result) -> str:
    """The reference's per-request table, in the CSV that kv_sim writes."""
    return REQUEST_HEADER + "".join(
        f"{o.id},{o.arrival},{o.prompt},{o.output},{o.first_admit},{o.finish},{o.preemptions},{int(o.rejected)}\n"
        for o in res.outcomes
    )


def run_sim(
    tmp: Path, spec: Spec, reqs: list[Request], max_len: int, phi: int = 0
) -> tuple[dict, str, str]:
    trace = write(tmp / "run.trace", reqs)
    steps = tmp / "steps.csv"
    per_request = tmp / "requests.csv"
    done = subprocess.run(
        [str(KV_SIM), "--trace", str(trace), *options(spec, max_len), "--phi", str(phi),
         "--steps", str(steps), "--requests", str(per_request), "--json", "--check"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout), steps.read_text(), per_request.read_text()


def expected_summary(res: Result, capacity: int, phi: int) -> dict:
    """The numbers of the reference, named as in kv_sim's JSON."""
    out: dict = {
        "steps": res.steps, "finished": res.finished, "rejected": res.rejected,
        "preemptions": res.preemptions, "recomputed_tokens": res.recomputed,
        "tokens_generated": res.tokens_generated,
        "elapsed": res.elapsed(phi or None), "throughput": res.throughput(phi or None),
        "mean_batch_all": res.mean_batch(saturated_only=False),
        "normalized_latency_mean": res.mean_normalized_latency(phi or None),
        "normalized_latency_p95": res.normalized_latency_percentile(0.95, phi or None),
        "unfilled_per_sequence_saturated": res.mean_unfilled_per_sequence(),
    }  # fmt: skip
    if any(res.saturated):
        shares = res.shares()
        sat = [i for i, s in enumerate(res.saturated) if s]
        out["mean_batch_saturated"] = res.mean_batch()
        out["shares_saturated"] = {
            "token_states": shares["token states"], "reservation": shares["reservation"],
            "internal_fragmentation": shares["internal fragmentation"], "unallocated": shares["unallocated"],
        }  # fmt: skip
        out["stranded_share_saturated"] = (
            sum(res.external[i] for i in sat) / len(sat) / capacity
        )
    return out


def assert_same(
    tmp: Path, spec: Spec, reqs: list[Request], max_len: int, phi: int = 0
) -> Result:
    res = simulate(make_reference(spec, max_len), reqs, max_len, check=True)
    summary, steps, per_request = run_sim(tmp, spec, reqs, max_len, phi)
    assert per_request == requests_csv(res), f"{spec}: the per-request table differs"
    expected = steps_csv(res)
    if expected != steps:
        for i, (e, a) in enumerate(
            zip(expected.splitlines(), steps.splitlines(), strict=False)
        ):
            assert e == a, f"{spec} line {i}:\n--- reference\n{e}\n--- C++\n{a}"
        pytest.fail(
            f"{spec}: different lengths ({len(expected.splitlines())} vs {len(steps.splitlines())})"
        )
    capacity = spec[1] * spec[2] if spec[0] == "paged" else spec[1]
    want = expected_summary(res, capacity, phi)
    for key, value in want.items():
        got = summary[key]
        if value is None:
            assert got is None, (key, got)
        elif isinstance(value, dict):
            assert got == pytest.approx(value, rel=1e-9), key
        else:
            assert got == pytest.approx(value, rel=1e-9), (key, got, value)
    if not any(res.saturated):
        assert (
            summary["shares_saturated"] is None
            and summary["mean_batch_saturated"] is None
        )
    assert summary["error"] is None
    return res


EXAMPLE = [Request(0, 0, 5, 5), Request(1, 0, 4, 7), Request(2, 0, 3, 6)]


# ------------------------------------------------------------------ the worked example


def test_the_worked_example_of_the_design(tmp_path):
    res = assert_same(tmp_path, ("paged", 6, 4, 0), EXAMPLE, 24)
    assert (res.steps, res.preemptions, res.recomputed, res.finished) == (8, 1, 6, 3)


def test_the_worked_example_against_max_reservation_takes_18_steps(tmp_path):
    res = assert_same(tmp_path, ("contiguous", 24, "max"), EXAMPLE, 24)
    assert res.steps == 18 and res.batch == [1] * 18


# ------------------------------------------------------------------ random small workloads


def random_workload(rng: random.Random, max_len: int) -> list[Request]:
    """Small requests, arriving over time, some too long to ever be admitted (they are rejected)."""
    return [
        Request(
            i,
            rng.randrange(0, 25),
            rng.randint(1, max_len // 2 + 4),
            rng.randint(1, max_len // 2 + 4),
        )
        for i in range(rng.randint(1, 30))
    ]


@pytest.mark.parametrize("seed", range(25))
def test_random_workloads_on_the_paged_allocator(seed, tmp_path):
    rng = random.Random(seed)
    block_size = rng.choice([1, 2, 4, 8])
    blocks = rng.randint(6, 24)
    capacity = blocks * block_size
    reqs = random_workload(rng, capacity)
    # any watermark below the pool: the larger ones reject the longer requests
    assert_same(
        tmp_path,
        ("paged", blocks, block_size, rng.randint(0, blocks - 1)),
        reqs,
        capacity,
    )


@pytest.mark.parametrize("policy", ["max", "pow2", "oracle"])
@pytest.mark.parametrize("seed", range(15))
def test_random_workloads_on_the_contiguous_baselines(seed, policy, tmp_path):
    rng = random.Random(100 + seed)
    capacity = rng.randint(40, 120)
    assert_same(
        tmp_path,
        ("contiguous", capacity, policy),
        random_workload(rng, capacity),
        capacity,
    )


def test_the_random_workloads_really_preempt_and_reject():
    """Guards the tests above: a comparison on runs that never preempt or reject proves little."""
    totals = {"preempt": 0, "reject": 0, "resume": 0}
    for seed in range(25):
        rng = random.Random(seed)
        block_size, blocks = rng.choice([1, 2, 4, 8]), rng.randint(6, 24)
        res = simulate(
            PagedAllocator(blocks, block_size, rng.randint(0, blocks - 1)),
            reqs := random_workload(rng, blocks * block_size),
            blocks * block_size,
        )
        totals["preempt"] += res.preemptions
        totals["reject"] += res.rejected
        totals["resume"] += res.recomputed > 0
        assert res.finished + res.rejected == len(reqs)
    assert all(v >= 5 for v in totals.values()), totals


# ------------------------------------------------------------------ the two datasets, paper-sized

SPECS = [
    ("paged", 983, 16, 0),
    ("paged", 983, 16, 40),
    ("paged", 983, 16, 100),
    ("contiguous", 15728, "max"),
    ("contiguous", 15728, "pow2"),
    ("contiguous", 15728, "oracle"),
    ("buddy", 15728, "max"),
    ("buddy", 15728, "pow2"),
    ("buddy", 15728, "oracle"),
]
ids = lambda s: "-".join(map(str, s))


@pytest.mark.parametrize("spec", SPECS, ids=ids)
def test_a_sharegpt_like_trace_on_the_memory_of_the_paper(spec, tmp_path):
    reqs = workload(
        150, mean_prompt=161.31, mean_output=337.99, sigma=1.0, max_len=2048, seed=1
    )
    res = assert_same(tmp_path, spec, reqs, 2048)
    assert res.steps > 500  # a long run, not a toy


@pytest.mark.parametrize("spec", SPECS, ids=ids)
def test_an_alpaca_like_trace_with_poisson_arrivals(spec, tmp_path):
    """Short requests arriving over time (not all at step 0): idle steps, a queue that comes and goes."""
    trace = generate(300, 19.31, 58.45, 0.7, 2048, seed=3, rate=0.4)
    reqs = [Request(t.id, t.arrival, t.prompt, t.output) for t in trace]
    assert max(r.arrival for r in reqs) > 300  # they really arrive over time
    assert_same(tmp_path, spec, reqs, 2048)


@pytest.mark.parametrize("phi", [0, 64, 1024])
def test_the_prefill_cost_model_gives_the_same_throughput(phi, tmp_path):
    reqs = workload(
        100, mean_prompt=161.31, mean_output=337.99, sigma=1.0, max_len=2048, seed=2
    )
    assert_same(tmp_path, ("paged", 983, 16, 40), reqs, 2048, phi)


def test_the_default_watermark_makes_far_fewer_preemptions_than_none(tmp_path):
    reqs = workload(
        150, mean_prompt=161.31, mean_output=337.99, sigma=1.0, max_len=2048, seed=1
    )
    none = assert_same(tmp_path, ("paged", 983, 16, 0), reqs, 2048)
    default = assert_same(tmp_path, ("paged", 983, 16, 40), reqs, 2048)
    assert none.preemptions > 100 and default.preemptions < none.preemptions / 3


# ------------------------------------------------------------------ the tool


def sim(*args: str, stdin: str | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(KV_SIM), *args], input=stdin, capture_output=True, text=True, check=False
    )


def test_a_run_is_deterministic(tmp_path):
    trace = tmp_path / "t.trace"
    with trace.open("w") as f:
        write_trace(f, generate(200, 161.31, 337.99, 1.0, 2048, seed=7, rate=0.3))
    runs = []
    for i in range(2):
        steps = tmp_path / f"steps{i}.csv"
        done = sim(
            "--trace", str(trace), "--steps", str(steps), "--json", "--phi", "256"
        )
        runs.append((done.stdout, steps.read_text()))
    assert runs[0] == runs[1] and runs[0][0].startswith("{")


def test_the_order_of_the_lines_of_a_trace_does_not_matter(tmp_path):
    reqs = generate(120, 40, 80, 0.8, 512, seed=2, rate=0.5)
    shuffled = list(reqs)
    random.Random(0).shuffle(shuffled)
    outs = []
    for i, order in enumerate((reqs, shuffled)):
        trace = tmp_path / f"{i}.trace"
        with trace.open("w") as f:
            write_trace(f, order)
        outs.append(
            sim(
                "--trace",
                str(trace),
                "--capacity-tokens",
                "4096",
                "--max-len",
                "512",
                "--json",
            ).stdout
        )
    assert outs[0] == outs[1] and '"finished": 120' in outs[0]


def test_the_trace_can_come_from_standard_input():
    text = "# forge-kv-trace v1\n0,0,5,5\n1,0,4,7\n2,0,3,6\n"
    done = sim(
        "--trace",
        "-",
        "--capacity-tokens",
        "24",
        "--block-size",
        "4",
        "--watermark",
        "0",
        "--max-len",
        "24",
        "--json",
        stdin=text,
    )
    summary = json.loads(done.stdout)
    assert (summary["steps"], summary["preemptions"], summary["recomputed_tokens"]) == (
        8,
        1,
        6,
    )


def test_the_text_summary_says_what_happened(tmp_path):
    trace = write(tmp_path / "e.trace", EXAMPLE)
    out = sim(
        "--trace",
        str(trace),
        "--capacity-tokens",
        "24",
        "--block-size",
        "4",
        "--watermark",
        "0",
        "--max-len",
        "24",
    ).stdout
    assert "paged" in out and "6 blocks of 4" in out and "steps                8" in out
    assert "1 (6 tokens recomputed)" in out and "token states" in out


def test_a_workload_too_small_to_fill_the_memory_is_said_so_not_averaged(tmp_path):
    trace = write(tmp_path / "s.trace", [Request(0, 0, 3, 3)])
    out = sim("--trace", str(trace), "--json").stdout
    summary = json.loads(out)
    assert (
        summary["mean_batch_saturated"] is None and summary["shares_saturated"] is None
    )
    assert summary["mean_batch_all"] == 1.0
    assert "too small" in sim("--trace", str(trace)).stdout


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ([], "--trace is required"),
        (["--trace"], "needs a value"),
        (["--trace", "x", "--bogus"], "unknown option '--bogus'"),
        (["--trace", "x", "--capacity-tokens", "abc"], "needs an integer"),
        (["--trace", "x", "--allocator", "buddy"], "unknown allocator 'buddy'"),
        (["--trace", "x", "--allocator", "contiguous-best"], "unknown allocator"),
        (
            ["--trace", "x", "--capacity-tokens", "100", "--block-size", "16"],
            "must divide the capacity",
        ),
        (["--trace", "x", "--watermark", "lots"], "--watermark needs"),
        (["--trace", "x", "--capacity-tokens", "0"], "must be positive"),
        (
            [
                "--trace",
                "x",
                "--allocator",
                "contiguous-max",
                "--capacity-tokens",
                "100",
                "--max-len",
                "200",
            ],
            "must fit the memory",
        ),
    ],
)
def test_a_bad_option_is_exit_2_with_a_message(args, message, tmp_path):
    done = sim(*args)
    assert done.returncode == 2 and message in done.stderr, done.stderr


def test_a_missing_trace_file_is_exit_1(tmp_path):
    done = sim("--trace", str(tmp_path / "nope.trace"))
    assert done.returncode == 1 and "cannot open" in done.stderr


def test_the_check_flag_verifies_the_allocator_at_every_step(tmp_path):
    trace = write(tmp_path / "c.trace", EXAMPLE)
    done = sim(
        "--trace",
        str(trace),
        "--capacity-tokens",
        "24",
        "--block-size",
        "4",
        "--watermark",
        "0",
        "--max-len",
        "24",
        "--check",
    )
    assert done.returncode == 0


@pytest.mark.parametrize("capacity", [15728, 4096, 1600])
def test_the_default_watermark_is_four_percent_of_the_pool_rounded_up(
    capacity, tmp_path
):
    trace = write(tmp_path / "d.trace", [Request(0, 0, 3, 3)])
    got = json.loads(
        sim("--trace", str(trace), "--capacity-tokens", str(capacity), "--json").stdout
    )
    blocks = capacity // 16
    assert got["blocks"] == blocks and got["watermark_blocks"] == -(
        -blocks * 4 // 100
    )  # ceil(0.04 * blocks)
    explicit = json.loads(
        sim(
            "--trace",
            str(trace),
            "--capacity-tokens",
            str(capacity),
            "--watermark",
            str(got["watermark_blocks"]),
            "--json",
        ).stdout
    )
    assert explicit == got


def test_the_buddy_and_first_fit_baselines_really_are_different_runs(tmp_path):
    """Guards the comparison: if kv_sim ran first fit for "buddy" the tests above could still pass."""
    reqs = workload(
        150, mean_prompt=161.31, mean_output=337.99, sigma=1.0, max_len=2048, seed=1
    )
    first_fit, _, _ = run_sim(tmp_path, ("contiguous", 15728, "oracle"), reqs, 2048)
    buddy, _, _ = run_sim(tmp_path, ("buddy", 15728, "oracle"), reqs, 2048)
    assert (
        buddy["allocator"] == "buddy-oracle"
        and first_fit["allocator"] == "contiguous-oracle"
    )
    # rounding to powers of two and splitting waste more memory: a smaller batch, more internal waste
    assert buddy["mean_batch_saturated"] < first_fit["mean_batch_saturated"]
    assert (
        buddy["shares_saturated"]["internal_fragmentation"]
        > first_fit["shares_saturated"]["internal_fragmentation"]
    )
    assert buddy["stranded_share_saturated"] != first_fit["stranded_share_saturated"]


def test_the_per_request_table_of_the_worked_example(tmp_path):
    """A and B are admitted at step 0 and finish at 4 and 6; C is admitted at 0, preempted at 3,
    admitted again at 5 and finishes at 7."""
    _, _, table = run_sim(tmp_path, ("paged", 6, 4, 0), EXAMPLE, 24)
    assert (
        table == REQUEST_HEADER + "0,0,5,5,0,4,0,0\n1,0,4,7,0,6,0,0\n2,0,3,6,0,7,1,0\n"
    )


def test_the_latency_of_the_worked_example_is_worked_out_by_hand(tmp_path):
    """With free prefill: A takes steps 0..4 (5 iterations) for 5 tokens, B 7 for 7, C 8 for 6."""
    summary, _, _ = run_sim(tmp_path, ("paged", 6, 4, 0), EXAMPLE, 24)
    assert summary["normalized_latency_mean"] == pytest.approx(
        (5 / 5 + 7 / 7 + 8 / 6) / 3
    )
    assert summary["normalized_latency_p95"] == pytest.approx(
        8 / 6
    )  # nearest rank of 3: the largest
    # with prefill costing phi = 6 tokens per iteration: 12 prompt tokens at step 0, 6 again at step 5
    slow, _, _ = run_sim(tmp_path, ("paged", 6, 4, 0), EXAMPLE, 24, phi=6)
    after = lambda s: (s + 1) + (12 / 6) + (6 / 6 if s >= 5 else 0)
    assert slow["normalized_latency_mean"] == pytest.approx(
        (after(4) / 5 + after(6) / 7 + after(7) / 6) / 3
    )


def test_rejected_requests_have_no_admission_and_no_finish_and_are_left_out_of_the_latency(
    tmp_path,
):
    reqs = [
        Request(0, 0, 10, 10),
        Request(1, 0, 2, 2),
    ]  # the first needs 20 slots: over 4 x 4
    summary, _, table = run_sim(tmp_path, ("paged", 4, 4, 0), reqs, 16)
    assert table == REQUEST_HEADER + "0,0,10,10,-1,-1,0,1\n1,0,2,2,0,1,0,0\n"
    assert summary["normalized_latency_mean"] == pytest.approx(
        2 / 2
    )  # only request 1 finished
