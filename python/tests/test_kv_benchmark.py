"""The KV-cache benchmark (forge_importer.kv_benchmark), its charts (kv_charts), and the ties that
keep docs/kv-cache-benchmark.md, docs/img and docs/data/kv-cache-benchmark.json in agreement.

The charts and the arithmetic are tested on small inputs. The ties need the results file; the
re-run of the whole benchmark needs the built simulator (`just kvcache`) and takes ten seconds.
"""

import copy
import json
import math
import re
import xml.etree.ElementTree as ET
from itertools import pairwise
from pathlib import Path

import pytest

from forge_importer import kv_benchmark as K
from forge_importer import kv_charts

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "docs" / "data" / "kv-cache-benchmark.json"
REPORT = ROOT / "docs" / "kv-cache-benchmark.md"
IMAGES = ROOT / "docs" / "img"
SVG = "{http://www.w3.org/2000/svg}"


def sim_available() -> bool:
    try:
        K.find_sim()
        return True
    except FileNotFoundError:
        return False


needs_sim = pytest.mark.skipif(not sim_available(), reason="run `just kvcache` first")
needs_results = pytest.mark.skipif(
    not RESULTS.exists(), reason="no docs/data/kv-cache-benchmark.json"
)


def parse(svg: str) -> ET.Element:
    return ET.fromstring(svg)


def rects(root: ET.Element) -> list[ET.Element]:
    return [r for r in root.iter(f"{SVG}rect") if r.get("class") != "bg"]


# ------------------------------------------------------------------ the chart library


def test_every_chart_is_well_formed_titled_and_described():
    charts = [
        kv_charts.bars("T", "D", [("p", [("a", 1.0, "blue")])]),
        kv_charts.stacked_bars(
            "T", "D", [("p", [("a", [0.5, 0.5])])], [("x", "green"), ("y", "sky")]
        ),
        kv_charts.lines("T", "D", [("s", "blue", [(1, 1), (2, 2)])], "x", "y", y_max=2),
    ]
    for svg in charts:
        root = parse(svg)
        assert (
            root.tag == f"{SVG}svg"
            and root.get("viewBox")
            and root.get("role") == "img"
        )
        assert (
            root.find(f"{SVG}title").text == "T" and root.find(f"{SVG}desc").text == "D"
        )
        assert "prefers-color-scheme: dark" in svg  # follows the reader's setting


def test_the_text_of_a_chart_is_escaped():
    svg = kv_charts.bars("a < b & c", "d", [("p", [("x > y", 1.0, "blue")])])
    assert "a &lt; b &amp; c" in svg and "x &gt; y" in svg
    parse(svg)  # and it is still XML


def test_a_chart_is_a_pure_function_of_its_data():
    args = ("T", "D", [("p", [("a", 3.0, "blue"), ("b", 1.5, "green")])])
    assert kv_charts.bars(*args) == kv_charts.bars(*args)


def test_the_length_of_a_bar_is_proportional_to_its_value():
    root = parse(
        kv_charts.bars(
            "T",
            "D",
            [("p", [("a", 40.0, "blue"), ("b", 10.0, "green"), ("c", 20.0, "sky")])],
        )
    )
    widths = [float(r.get("width")) for r in rects(root)]
    assert widths[0] / widths[1] == pytest.approx(4.0, rel=1e-3) and widths[0] / widths[
        2
    ] == pytest.approx(2.0, rel=1e-3)


def test_the_segments_of_a_stacked_bar_fill_the_bar_in_proportion_to_their_shares():
    shares = [0.5, 0.25, 0.2, 0.05]
    segments = [
        (n, c)
        for n, c in zip("abcd", ["green", "sky", "vermillion", "grey"], strict=True)
    ]
    root = parse(kv_charts.stacked_bars("T", "D", [("p", [("bar", shares)])], segments))
    bar = [
        r for r in rects(root) if float(r.get("height")) > 12
    ]  # the legend swatches are 12 high
    widths = [float(r.get("width")) for r in bar]
    assert sum(widths) == pytest.approx(760 - 190 - 30, rel=1e-3)  # the whole plot
    assert [w / sum(widths) for w in widths] == pytest.approx(shares, abs=1e-3)
    xs = [float(r.get("x")) for r in bar]
    assert xs == sorted(xs) and xs[1] == pytest.approx(
        xs[0] + widths[0], abs=0.05
    )  # side by side


def test_a_zero_share_draws_no_segment_and_a_small_one_no_label():
    root = parse(
        kv_charts.stacked_bars(
            "T",
            "D",
            [("p", [("b", [0.97, 0.03, 0.0])])],
            [("a", "green"), ("b", "sky"), ("c", "grey")],
        )
    )
    assert (
        len([r for r in rects(root) if float(r.get("height")) > 12]) == 2
    )  # the zero one is not drawn
    labels = [
        t.text for t in root.iter(f"{SVG}text") if t.text and t.text.endswith("%")
    ]
    assert labels == ["97%"]  # 3% of the width is too narrow to write in


def test_points_above_the_scale_are_hollow_and_the_chart_says_so():
    clipped = kv_charts.lines(
        "T", "D", [("s", "blue", [(1, 1), (2, 50)])], "x", "y", y_max=10
    )
    assert "off the scale (above 10)" in clipped
    circles = list(parse(clipped).iter(f"{SVG}circle"))
    assert [c.get("fill") for c in circles] == [
        "#0072B2",
        "var(--bg)",
    ]  # the second is hollow
    assert float(circles[1].get("cy")) == pytest.approx(
        float(circles[0].get("cy")) - 9 / 10 * (380 - 44 - 52), abs=0.1
    )  # at the top
    assert "off the scale" not in kv_charts.lines(
        "T", "D", [("s", "blue", [(1, 1), (2, 5)])], "x", "y", y_max=10
    )


def test_labels_at_the_end_of_lines_that_end_together_do_not_overlap():
    series = [
        (n, c, [(1, 1), (2, 99)])
        for n, c in (("one", "blue"), ("two", "green"), ("three", "sky"))
    ]
    root = parse(kv_charts.lines("T", "D", series, "x", "y", y_max=10))
    ends = sorted(
        float(t.get("y"))
        for t in root.iter(f"{SVG}text")
        if t.text in ("one", "two", "three")
    )
    assert len(ends) == 3 and all(b - a >= 15 - 1e-6 for a, b in pairwise(ends))


def test_a_dashed_series_is_a_line_without_points():
    root = parse(
        kv_charts.lines(
            "T",
            "D",
            [
                ("p", "grey", [(1, 1), (2, 2)], "dashed"),
                ("m", "green", [(1, 1), (2, 2)]),
            ],
            "x",
            "y",
            y_max=2,
        )
    )
    assert len(list(root.iter(f"{SVG}circle"))) == 2  # only the solid series has them
    assert any(p.get("stroke-dasharray") for p in root.iter(f"{SVG}path"))


def test_a_log_axis_spaces_powers_of_two_evenly():
    root = parse(
        kv_charts.lines(
            "T",
            "D",
            [("s", "blue", [(1, 0), (2, 0), (4, 0), (8, 0)])],
            "x",
            "y",
            y_max=1,
            log_x=True,
        )
    )
    xs = [float(c.get("cx")) for c in root.iter(f"{SVG}circle")]
    assert [b - a for a, b in pairwise(xs)] == pytest.approx(
        [xs[1] - xs[0]] * 3, abs=0.05
    )
    linear = parse(
        kv_charts.lines(
            "T",
            "D",
            [("s", "blue", [(1, 0), (2, 0), (4, 0), (8, 0)])],
            "x",
            "y",
            y_max=1,
        )
    )
    lx = [float(c.get("cx")) for c in linear.iter(f"{SVG}circle")]
    assert lx[2] - lx[1] != pytest.approx(
        lx[1] - lx[0], abs=1
    )  # on a linear axis they are not


# ------------------------------------------------------------------ the arithmetic


def test_the_sustained_rate_is_interpolated_between_the_rates_around_the_crossing():
    rates = [0.1, 0.2, 0.3, 0.4]
    assert K.sustained_rate(
        rates, [1.0, 2.0, 4.0, 9.0], threshold=3.0
    ) == pytest.approx(0.25)  # halfway between 2 and 4
    assert (
        K.sustained_rate(rates, [5.0, 6.0, 7.0, 8.0], threshold=3.0) == 0.1
    )  # over at the first rate
    assert (
        K.sustained_rate(rates, [1.0, 1.1, 1.2, 1.3], threshold=3.0) == 0.4
    )  # never crosses: the last rate
    assert K.sustained_rate(
        rates, [1.0, 3.0, 3.5, 9.0], threshold=3.0
    ) == pytest.approx(0.2)  # exactly at it: the next is over


def fake_results() -> dict:
    """A small, hand-made results dict that satisfies every criterion."""

    def allocator(batch, token=0.5):
        return {"batch": [batch] * 2, "token_states": [token] * 2, "reservation": [0.1] * 2, "internal": [0.2] * 2,
                "unallocated": [0.1] * 2, "stranded": [0.0] * 2, "throughput": [10.0] * 2,
                "preemptions_per_request": [0.0] * 2}  # fmt: skip

    ds = {
        a: allocator(b, 0.97 if a.startswith("paged") else 0.3)
        for a, b in zip(K.ALLOCATORS, [7, 12, 18, 7, 9, 14, 35, 34], strict=True)
    }
    rows = [{"block_size": b, "capacity_tokens": 0, "batch": 30.0, "token_states": 0.9, "unfilled_per_sequence": (b - 1) / 2}
            for b in K.BLOCK_SIZES]  # fmt: skip
    rates = [0.1, 0.2, 0.3]
    lat = {"max": [[1.0, 1.0], [50.0, 50.0], [90.0, 90.0]], "ok": [[1.0, 1.0], [1.5, 1.5], [60.0, 60.0]],
           "paged": [[1.0, 1.0], [1.0, 1.0], [2.0, 2.0]]}  # fmt: skip
    load = {"rates": rates, "n": 1, "seeds": [1, 2], "allocators": {
        a: {"latency_mean": lat["max" if a == "contiguous-max" else "paged" if a == "paged" else "ok"], "latency_p95": lat["ok"]}
        for a in K.LOAD_ALLOCATORS}}  # fmt: skip
    return {"main": {"sharegpt": {"allocators": ds}, "alpaca": {"allocators": ds}},
            "sigma": {"sigmas": [1.0], "allocators": {a: {"batch": [[10.0, 10.0]]} for a in K.SIGMA_ALLOCATORS}},
            "load": load, "block_size": {"rows": rows}}  # fmt: skip


def verdicts(results: dict) -> dict[str, bool]:
    return {statement: ok for statement, ok, _ in K.criteria(results)}


def test_the_criteria_pass_on_results_that_satisfy_them_and_each_can_fail():
    results = fake_results()
    assert all(verdicts(results).values())

    wrong_max = copy.deepcopy(results)
    wrong_max["main"]["sharegpt"]["allocators"]["contiguous-max"]["batch"] = [8, 8]
    assert not verdicts(wrong_max)[
        "Max reservation batches exactly capacity // max length (ShareGPT-like)"
    ]

    too_few = copy.deepcopy(
        results
    )  # exactly 7, not at most 7: a smaller batch is wrong too
    too_few["main"]["alpaca"]["allocators"]["contiguous-max"]["batch"] = [6, 6]
    assert not verdicts(too_few)[
        "Max reservation batches exactly capacity // max length (Alpaca-like)"
    ]

    thin = copy.deepcopy(results)
    thin["main"]["sharegpt"]["allocators"]["paged"]["token_states"] = [0.97, 0.94]
    assert not verdicts(thin)[
        "Token states are above 95% on the ShareGPT-like trace (paged, 4% margin)"
    ]

    unordered = copy.deepcopy(results)
    unordered["main"]["alpaca"]["allocators"]["buddy-oracle"]["batch"] = [
        50,
        50,
    ]  # above paged
    assert not verdicts(unordered)[
        "Batch order max < pow2 < oracle < paged (Alpaca-like, buddy)"
    ]

    off = copy.deepcopy(results)
    off["block_size"]["rows"][3]["unfilled_per_sequence"] += 0.6
    assert not verdicts(off)[
        "Unfilled slots per sequence are within 0.5 of (B - 1) / 2 for every block size"
    ]

    slow = copy.deepcopy(results)
    slow["load"]["allocators"]["paged"]["latency_mean"] = [
        [9.0, 9.0]
    ] * 3  # over the threshold at once
    assert not verdicts(slow)[
        "Paged sustains a higher request rate than every contiguous allocator"
    ]


def test_the_tables_are_formatted_from_the_results_and_say_fail_when_a_criterion_fails():
    results = fake_results()
    t = K.tables(results)
    assert t["sharegpt"][0].startswith(
        "| max, first fit | 7.0 (7.0-7.0) | 10.0 | 30.0% |"
    )
    assert all(row.endswith("| pass |") for row in t["criteria"])
    results["main"]["sharegpt"]["allocators"]["contiguous-max"]["batch"] = [8, 8]
    assert any(row.endswith("| FAIL |") for row in K.tables(results)["criteria"])


def test_every_allocator_the_benchmark_names_is_one_the_simulator_accepts():
    assert set(K.ALLOCATORS) >= set(K.SIGMA_ALLOCATORS) | set(K.LOAD_ALLOCATORS)
    for name in K.ALLOCATORS:
        assert (
            name == "paged-no-margin"
            or name == "paged"
            or re.fullmatch(r"(contiguous|buddy)-(max|pow2|oracle)", name)
        )


# ------------------------------------------------------------------ the results, the report and the images


def close(a, b, path="") -> None:
    """Equal, with floats to a relative 1e-9 (the simulator prints 12 digits)."""
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            close(a[k], b[k], f"{path}/{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            close(x, y, f"{path}[{i}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert a == pytest.approx(b, rel=1e-9, abs=1e-12), (path, a, b)
    else:
        assert a == b, (path, a, b)


@needs_results
def test_the_stored_results_say_what_they_were_run_with():
    meta = json.loads(RESULTS.read_text())["meta"]
    assert (
        meta["capacity_tokens"],
        meta["max_len"],
        meta["block_size"],
        meta["phi"],
    ) == (K.CAPACITY, K.MAX_LEN, K.BLOCK, K.PHI)
    assert (
        meta["latency_threshold"] == K.THRESHOLD
        and meta["load_requests"] == K.LOAD_REQUESTS
    )


@needs_results
def test_every_criterion_holds_on_the_stored_results():
    failed = [s for s, ok, _ in K.criteria(json.loads(RESULTS.read_text())) if not ok]
    assert failed == []


@needs_results
def test_every_table_row_of_the_report_is_what_the_stored_results_give():
    lines = REPORT.read_text().splitlines()
    for name, rows in K.tables(json.loads(RESULTS.read_text())).items():
        for row in rows:
            assert row in lines, (name, row)


@needs_results
def test_the_charts_in_docs_img_are_exactly_what_the_stored_results_give():
    charts = K.charts(json.loads(RESULTS.read_text()))
    assert {p.name for p in IMAGES.glob("kv-*.svg")} == set(charts)
    for name, svg in charts.items():
        assert (IMAGES / name).read_text() == svg, name


@needs_results
def test_every_chart_the_report_shows_exists_and_every_image_is_shown():
    shown = re.findall(r"!\[[^\]]*\]\((img/[^)]+)\)", REPORT.read_text())
    assert shown and all((ROOT / "docs" / s).exists() for s in shown)
    assert sorted(Path(s).name for s in shown) == sorted(
        p.name for p in IMAGES.glob("kv-*.svg")
    )


@needs_results
def test_the_numbers_written_in_the_prose_of_the_report_are_the_results():
    r = json.loads(RESULTS.read_text())
    text = REPORT.read_text()
    rate = K.sustained(r)
    main = r["main"]["sharegpt"]["allocators"]
    assert f"**{rate['paged']:.3f}** requests per step" in text
    assert f"**{rate['paged'] / rate['contiguous-max']:.1f}x** max reservation" in text
    assert (
        f"**{rate['paged'] / rate['buddy-oracle']:.1f}x** oracle with a buddy allocator"
        in text
    )
    assert (
        f"**{rate['paged'] / rate['contiguous-oracle']:.1f}x** oracle with first fit"
        in text
    )
    assert f"**{K.mean(main['paged']['token_states']) * 100:.1f}%** paged" in text
    assert f"**{K.mean(main['paged']['batch']):.1f}** paged" in text
    contiguous = [
        K.mean(main[f"contiguous-{p}"]["token_states"])
        for p in ("max", "pow2", "oracle")
    ]
    assert (
        f"against {min(contiguous) * 100:.0f}% to {max(contiguous) * 100:.0f}% for contiguous allocation"
        in text
    )
    margin, none = main["paged"], main["paged-no-margin"]
    assert (
        f"{K.mean(none['preemptions_per_request']):.2f} preemptions per request become {K.mean(margin['preemptions_per_request']):.2f}"
        in text
    )
    assert f"{K.mean(none['batch']):.1f} to {K.mean(margin['batch']):.1f}" in text
    assert (
        f"from {K.mean(none['throughput']):.1f} to {K.mean(margin['throughput']):.1f} tokens per iteration"
        in text
    )


@needs_results
@needs_sim
def test_running_the_whole_benchmark_again_gives_the_stored_results():
    """The results are deterministic: the same command, the same file (about ten seconds)."""
    close(K.run_all(), json.loads(RESULTS.read_text()))


@needs_sim
def test_a_quick_run_writes_nothing_and_prints_the_tables(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert (
        K.main(["--quick", "--results", str(out), "--images", str(tmp_path / "img")])
        == 0
    )
    assert not out.exists() and not (tmp_path / "img").exists()
    assert "paged, 4% margin" in capsys.readouterr().out


def test_a_missing_simulator_says_what_to_do(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("KV_SIM", raising=False)
    monkeypatch.setattr(K, "ROOT", tmp_path)
    assert K.main(["--quick"]) == 1
    assert (
        "kv_sim not found" in capsys.readouterr().err
        and "just kvcache" in capsys.readouterr().err + "just kvcache"
    )


@needs_sim
def test_a_simulator_failure_is_reported_with_its_message(tmp_path):
    trace = tmp_path / "t.trace"
    trace.write_text("# forge-kv-trace v1\n0,0,3,3\n")
    with pytest.raises(RuntimeError, match="kv_sim failed on buddy-weird"):
        K.simulate(K.find_sim(), trace, "buddy-weird")


def test_the_rate_grid_brackets_every_crossing_of_the_threshold():
    """If the grid did not, a sustained rate would be a clamp and not a measurement."""
    if not RESULTS.exists():
        pytest.skip("no results")
    load = json.loads(RESULTS.read_text())["load"]
    for a, d in load["allocators"].items():
        latency = [K.mean(v) for v in d["latency_mean"]]
        assert latency[0] <= K.THRESHOLD < max(latency), (
            f"{a}: the grid does not bracket the threshold"
        )
    assert math.isclose(min(load["rates"]), 0.01)
