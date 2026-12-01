"""The workload generator and the trace file format (forge_importer.kv_workload), and that the
Python reader and the C++ reader of the format agree on every file, valid or not.

The tests that run the C++ simulator are skipped when kv_sim is not built: `just kvcache`.
"""

import io
import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from forge_importer import kv_workload
from forge_importer.kv_workload import (
    PRESETS,
    TRACE_HEADER,
    TraceError,
    TraceRequest,
    generate,
    read_trace,
    write_trace,
)

ROOT = Path(__file__).resolve().parents[2]
KV_SIM = Path(os.environ.get("KV_SIM", ROOT / "build" / "kv_cache" / "kv_sim"))
needs_sim = pytest.mark.skipif(not KV_SIM.exists(), reason="run `just kvcache` first")

SHAREGPT = PRESETS["sharegpt"]


# ------------------------------------------------------------------ the generator


def test_the_same_seed_gives_the_same_workload_and_a_different_seed_a_different_one():
    a = generate(200, 100, 200, 1.0, 2048, seed=5)
    assert a == generate(200, 100, 200, 1.0, 2048, seed=5)
    assert a != generate(200, 100, 200, 1.0, 2048, seed=6)


def test_every_request_is_valid_and_fits_the_maximum_length():
    reqs = generate(2000, 161.31, 337.99, 1.0, 600, seed=1)
    assert [r.id for r in reqs] == list(range(2000))
    assert all(
        r.prompt >= 1 and r.output >= 1 and r.prompt + r.output <= 600 for r in reqs
    )
    assert len(reqs) == 2000  # the pairs that were too long were redrawn, not dropped


def test_the_means_are_the_asked_for_ones_when_the_cap_does_not_bite():
    reqs = generate(20000, 161.31, 337.99, 1.0, 10**9, seed=1)
    assert sum(r.prompt for r in reqs) / len(reqs) == pytest.approx(161.31, rel=0.05)
    assert sum(r.output for r in reqs) / len(reqs) == pytest.approx(337.99, rel=0.05)


def test_the_cap_lowers_the_means_as_the_documentation_says():
    capped = generate(20000, 161.31, 337.99, 1.0, 2048, seed=1)
    assert (
        sum(r.output for r in capped) / len(capped) < 337.99
    )  # redrawing removes the long ones


def test_a_shape_of_zero_gives_the_same_length_for_every_request():
    reqs = generate(50, 120, 80, 0.0, 1000, seed=3)
    assert {r.prompt for r in reqs} == {120} and {r.output for r in reqs} == {80}


def test_without_a_rate_everything_arrives_at_step_0():
    assert {r.arrival for r in generate(100, 10, 10, 0.5, 100, seed=1)} == {0}


def test_with_a_rate_arrivals_are_a_poisson_process_in_order():
    rate = 0.25
    reqs = generate(20000, 10, 10, 0.5, 100, seed=1, rate=rate)
    arrivals = [r.arrival for r in reqs]
    assert arrivals == sorted(arrivals)
    assert arrivals[-1] / len(arrivals) == pytest.approx(
        1 / rate, rel=0.05
    )  # the mean gap is 1 / rate
    # a Poisson process: the arrivals per step have a mean and a variance that are both about `rate`
    counts = [0] * (arrivals[-1] + 1)
    for a in arrivals:
        counts[a] += 1
    mean = sum(counts) / len(counts)
    variance = sum((c - mean) ** 2 for c in counts) / len(counts)
    assert mean == pytest.approx(rate, rel=0.05) and variance == pytest.approx(
        rate, rel=0.1
    )


def test_arrivals_are_the_floors_of_the_running_sum_of_exponential_gaps():
    """Pins the definition (floor, not round) and the stream the gaps come from."""
    import random

    gaps, t, expected = random.Random(7 + 1_000_003), 0.0, []
    for _ in range(40):
        t += gaps.expovariate(0.5)
        expected.append(int(t))
    assert [
        r.arrival for r in generate(40, 10, 10, 0.5, 100, seed=7, rate=0.5)
    ] == expected


def test_a_pair_exactly_at_the_maximum_length_is_allowed():
    reqs = generate(
        5, 1, 1, 0.0, 2, seed=1
    )  # every pair is (1, 1): prompt + output == max_len
    assert [(r.prompt, r.output) for r in reqs] == [(1, 1)] * 5


def test_the_arrival_process_does_not_change_the_lengths():
    """Arrivals have a random stream of their own: choosing one never changes the workload."""
    now = generate(300, 100, 200, 1.0, 2048, seed=9)
    later = generate(300, 100, 200, 1.0, 2048, seed=9, rate=0.7)
    assert [(r.prompt, r.output) for r in now] == [(r.prompt, r.output) for r in later]
    assert {r.arrival for r in later} != {0}


def test_the_presets_carry_the_means_of_the_papers_datasets():
    assert (SHAREGPT.mean_prompt, SHAREGPT.mean_output) == (
        161.31,
        337.99,
    )  # paper, Figure 11
    assert (PRESETS["alpaca"].mean_prompt, PRESETS["alpaca"].mean_output) == (
        19.31,
        58.45,
    )
    assert SHAREGPT.sigma > PRESETS["alpaca"].sigma  # ShareGPT is the more variable one


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n": -1},
        {"max_len": 1},
        {"sigma": -0.1},
        {"mean_prompt": 0},
        {"mean_output": -5},
        {"rate": 0},
    ],
)
def test_nonsense_parameters_are_refused(kwargs):
    params = {
        "n": 10,
        "mean_prompt": 10,
        "mean_output": 10,
        "sigma": 0.5,
        "max_len": 100,
        "seed": 1,
        **kwargs,
    }
    with pytest.raises(ValueError):
        generate(**params)


# ------------------------------------------------------------------ the format


def parse(text: str) -> list[TraceRequest]:
    return read_trace(io.StringIO(text))


def test_a_trace_survives_writing_and_reading():
    reqs = generate(300, 50, 90, 0.9, 1000, seed=4, rate=0.5)
    out = io.StringIO()
    write_trace(out, reqs, comments=["made by a test", "seed=4"])
    assert out.getvalue().startswith(
        TRACE_HEADER + "\n# made by a test\n# seed=4\n# id,arrival,prompt,output\n"
    )
    assert parse(out.getvalue()) == reqs


def test_comments_blank_lines_spaces_windows_line_ends_and_any_order_are_accepted():
    text = f"{TRACE_HEADER}\r\n# a note\r\n\r\n  7 , 3 ,10, 20\r\n2,0,007,8\n   \n# another\n"
    assert parse(text) == [TraceRequest(7, 3, 10, 20), TraceRequest(2, 0, 7, 8)]


BAD = [
    ("", "line 1: not a trace file: it is empty"),
    (
        "id,arrival,prompt,output\n0,0,1,1\n",
        "line 1: not a trace file: the first line must be",
    ),
    (f"{TRACE_HEADER}x\n0,0,1,1\n", "line 1: not a trace file"),
    (
        f"{TRACE_HEADER}\n0,0,1\n",
        "line 2: expected 4 fields (id,arrival,prompt,output), found 3",
    ),
    (
        f"{TRACE_HEADER}\n0,0,1,1,1\n",
        "line 2: expected 4 fields (id,arrival,prompt,output), found 5",
    ),
    (
        f"{TRACE_HEADER}\n\n0,0,1,1\nx,0,1,1\n",
        "line 4: id 'x' is not a non-negative integer",
    ),
    (
        f"{TRACE_HEADER}\n0,-1,1,1\n",
        "line 2: arrival '-1' is not a non-negative integer",
    ),
    (
        f"{TRACE_HEADER}\n0,0,1.5,1\n",
        "line 2: prompt '1.5' is not a non-negative integer",
    ),
    (
        f"{TRACE_HEADER}\n0,0,1,+2\n",
        "line 2: output '+2' is not a non-negative integer",
    ),
    (f"{TRACE_HEADER}\n0,,1,1\n", "line 2: arrival '' is not a non-negative integer"),
    (
        f"{TRACE_HEADER}\n0,0,1,99999999999999999999\n",
        "line 2: output '99999999999999999999' is not a non-negative integer",
    ),
    (f"{TRACE_HEADER}\n0,0,0,5\n", "line 2: prompt must be at least 1"),
    (f"{TRACE_HEADER}\n0,0,5,0\n", "line 2: output must be at least 1"),
    (f"{TRACE_HEADER}\n0,0,1,1\n# fine\n0,2,3,4\n", "line 4: duplicate id 0"),
    (
        f"{TRACE_HEADER}\n0,0,\u0663,1\n",
        "line 2: prompt '\u0663' is not a non-negative integer",
    ),  # an Arabic-Indic three
]


@pytest.mark.parametrize(
    ("text", "message"), BAD, ids=[m.split(":")[1].strip()[:40] for _, m in BAD]
)
def test_the_python_reader_names_the_line_and_the_problem(text, message):
    with pytest.raises(TraceError) as e:
        parse(text)
    assert str(e.value).startswith(message)


@needs_sim
@pytest.mark.parametrize(
    ("text", "message"), BAD, ids=[m.split(":")[1].strip()[:40] for _, m in BAD]
)
def test_the_cpp_reader_gives_the_same_message_for_the_same_file(
    text, message, tmp_path
):
    path = tmp_path / "bad.trace"
    path.write_text(text)
    done = subprocess.run(
        [str(KV_SIM), "--trace", str(path)], capture_output=True, text=True, check=False
    )
    assert done.returncode == 1
    assert f"{path}: {message}" in done.stderr, done.stderr


@needs_sim
def test_both_readers_read_the_same_valid_file_to_the_same_requests(tmp_path):
    text = f"{TRACE_HEADER}\r\n# note\r\n\r\n 9 , 5 ,10, 20\r\n2,0,007,8\n1,0,3,3\n"
    path = tmp_path / "ok.trace"
    path.write_text(text)
    done = subprocess.run(
        [str(KV_SIM), "--trace", str(path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    summary = json.loads(done.stdout)
    assert summary["requests"] == len(parse(text)) == 3
    assert summary["finished"] == 3 and summary["tokens_generated"] == 20 + 8 + 3


# ------------------------------------------------------------------ the command


def test_the_command_writes_a_trace_that_reads_back(tmp_path, capsys):
    path = tmp_path / "w.trace"
    assert (
        kv_workload.main(
            [
                "--preset",
                "alpaca",
                "--n",
                "50",
                "--seed",
                "3",
                "--rate",
                "0.5",
                "-o",
                str(path),
            ]
        )
        == 0
    )
    text = path.read_text()
    assert (
        "# generator: forge-kv-workload, preset alpaca" in text and "rate=0.5" in text
    )
    assert parse(text) == generate(50, 19.31, 58.45, 0.7, 2048, seed=3, rate=0.5)

    assert kv_workload.main(["--n", "5"]) == 0  # standard output
    assert parse(capsys.readouterr().out) == generate(
        5, 161.31, 337.99, 1.0, 2048, seed=1
    )


def test_the_command_overrides_the_preset_and_refuses_nonsense(tmp_path, capsys):
    path = tmp_path / "o.trace"
    assert (
        kv_workload.main(
            [
                "--n",
                "30",
                "--prompt-mean",
                "40",
                "--output-mean",
                "60",
                "--sigma",
                "0",
                "-o",
                str(path),
            ]
        )
        == 0
    )
    reqs = parse(path.read_text())
    assert {r.prompt for r in reqs} == {40} and {r.output for r in reqs} == {60}
    assert kv_workload.main(["--n", "-3"]) == 2
    assert "must not be negative" in capsys.readouterr().err


# ------------------------------------------------------------------ a bigger trace


@needs_sim
def test_a_trace_of_thousands_of_requests_runs_in_seconds_and_every_request_ends_up_somewhere(
    tmp_path,
):
    """Guards against the simulator's cost growing with the square of the queue."""
    path = tmp_path / "big.trace"
    with path.open("w") as f:
        write_trace(f, generate(4000, 161.31, 337.99, 1.0, 2048, seed=1))
    start = time.perf_counter()
    done = subprocess.run(
        [str(KV_SIM), "--trace", str(path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    elapsed = time.perf_counter() - start
    summary = json.loads(done.stdout)
    assert (
        summary["finished"] + summary["rejected"] == 4000 and summary["steps"] > 30000
    )
    assert (
        elapsed < 30
    )  # it takes a fraction of a second; the bound is for a loaded machine
