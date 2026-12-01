"""docs/kv-cache-writeup.md says things that can go stale: a table, ratios, the paper's numbers.
These tests tie each one to the benchmark results it quotes, and its links and images to files."""

import json
import re
from pathlib import Path

import pytest

from forge_importer import kv_benchmark as K

ROOT = Path(__file__).resolve().parents[2]
WRITEUP = ROOT / "docs" / "kv-cache-writeup.md"
RESULTS = ROOT / "docs" / "data" / "kv-cache-benchmark.json"
pytestmark = pytest.mark.skipif(
    not (WRITEUP.exists() and RESULTS.exists()), reason="no write-up or results"
)


def results() -> dict:
    return json.loads(RESULTS.read_text())


def test_the_headline_table_is_what_the_results_give():
    lines = WRITEUP.read_text().splitlines()
    rows = K.headline(results())
    assert len(rows) == 6
    for row in rows:
        assert row in lines, row


def test_every_relative_link_and_image_points_at_a_file_that_exists():
    text = WRITEUP.read_text()
    targets = re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", text)
    relative = [t for t in targets if not t.startswith(("http://", "https://"))]
    assert relative and [t for t in relative if not (WRITEUP.parent / t).exists()] == []
    assert (
        "img/kv-memory-breakdown.svg" in relative
        and "img/kv-latency-vs-rate.svg" in relative
    )


def test_the_ratios_and_paper_numbers_in_the_prose_are_the_results_and_the_papers():
    r, text = results(), WRITEUP.read_text()
    rate, sg = K.sustained(r), r["sigma"]
    main = r["main"]["sharegpt"]["allocators"]
    # 2.0x to 6.4x the request rate
    ratios = [rate["paged"] / rate[a] for a in K.LOAD_ALLOCATORS if a != "paged"]
    assert f"{min(ratios):.1f}x to {max(ratios):.1f}x the request rate" in text
    # the batch ratios across both datasets: 1.7x to 30x
    all_ratios = []
    for key in ("sharegpt", "alpaca"):
        a = r["main"][key]["allocators"]
        paged = K.mean(a["paged"]["batch"])
        all_ratios += [
            paged / K.mean(a[c]["batch"]) for c in a if not c.startswith("paged")
        ]
    assert (
        f"a batch of {min(all_ratios):.1f}x to {max(all_ratios):.0f}x more requests"
        in text
    )
    # the spread of the lengths: the advantage over the oracle across sigma
    ratio = lambda i: (
        K.mean(sg["allocators"]["paged"]["batch"][i])
        / K.mean(sg["allocators"]["contiguous-oracle"]["batch"][i])
    )
    assert (
        f"from {ratio(0):.2f}x to {ratio(len(sg['sigmas']) - 1):.2f}x across it" in text
    )
    # the margin: preemptions removed for a few percent of the batch
    margin, none = main["paged"], main["paged-no-margin"]
    loss = 1 - K.mean(margin["batch"]) / K.mean(none["batch"])
    assert f"for {loss * 100:.0f}% of the batch size" in text
    # the paper's numbers, and the buddy baselines against them
    assert (
        f"{K.PAPER_RATE_VS_MAX} against its max reservation baseline and {K.PAPER_RATE_VS_ORACLE} against its oracle"
        in text
    )
    assert (
        f"batch {K.mean(main['buddy-pow2']['batch']):.1f} and {K.mean(main['buddy-oracle']['batch']):.1f} requests"
        in text
    )
    assert f"{K.PAPER_BATCH['pow2']} and {K.PAPER_BATCH['oracle']}" in text
    assert "batches exactly `capacity // max length`" in text


def test_at_most_about_half_is_what_the_best_contiguous_allocator_reaches():
    """'Holds tokens in at most about half the memory': the largest share over the six, and over seeds."""
    best = max(
        K.mean(a["token_states"])
        for name, a in results()["main"]["sharegpt"]["allocators"].items()
        if not name.startswith("paged")
    )
    assert 0.45 < best < 0.55 and "at most about half" in WRITEUP.read_text()
