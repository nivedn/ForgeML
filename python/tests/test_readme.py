"""The README says things that can go stale: commands, links, counts and numbers. These tests tie
each to the thing it describes, so a change that makes the README untrue fails here."""

import os
import re
import tomllib
from pathlib import Path

import pytest

from forge_importer import demo, execute, verify

ROOT = Path(__file__).resolve().parents[2]
README = (ROOT / "README.md").read_text() if (ROOT / "README.md").exists() else ""
pytestmark = pytest.mark.skipif(
    not README, reason="no README.md at the repository root"
)


def test_every_relative_link_points_at_a_file_that_exists():
    links = re.findall(r"\]\(([^)#\s]+)(?:#[^)]*)?\)", README)
    relative = [
        link
        for link in links
        if not link.startswith(("http://", "https://", "mailto:"))
    ]
    assert relative  # the README does link to the docs
    assert [link for link in relative if not (ROOT / link).exists()] == []


def test_every_just_recipe_it_mentions_exists():
    recipes = set(
        re.findall(
            r"^([a-z][\w-]*)\b[^:\n]*:", (ROOT / "justfile").read_text(), re.MULTILINE
        )
    )
    mentioned = set(re.findall(r"`just ([a-z][\w-]*)", README))
    assert "demo" in mentioned and "check" in mentioned
    assert mentioned - recipes == set()


def test_every_command_line_tool_it_mentions_is_a_script_of_the_package():
    scripts = set(
        tomllib.loads((ROOT / "python" / "pyproject.toml").read_text())["project"][
            "scripts"
        ]
    )
    mentioned = set(re.findall(r"uv run (forge-[a-z-]+)", README))
    assert {"forge-run"} <= mentioned
    assert mentioned - scripts == set()


def test_the_paths_in_the_layout_section_exist():
    layout = re.search(r"## Layout\n\n```text\n(.*?)```", README, re.DOTALL).group(1)
    paths = [line.split()[0] for line in layout.splitlines() if line.strip()]
    assert [p for p in paths if not (ROOT / p).exists()] == []


def test_the_run_count_it_gives_is_what_the_harness_runs():
    runs = (
        len(verify.CASES)
        * len(verify.FRONTENDS)
        * len(verify.CONFIGS)
        * len(verify.make_inputs((2, 2)))
    )
    assert runs == 192 and "192 runs" in README


def test_the_benchmark_table_is_the_one_in_docs_benchmark():
    def rows(text):
        found = {}
        for line in text.splitlines():
            cells = [c.strip() for c in line.strip("|").split("|")]
            numbers = [
                c for c in cells[1:] if re.fullmatch(r"\*{0,2}\d+(\.\d+)?\*{0,2}x?", c)
            ]
            if line.startswith("| ") and len(numbers) >= 5:
                found[cells[0]] = [n.strip("*") for n in numbers if not n.endswith("x")]
        return found

    mine, theirs = rows(README), rows((ROOT / "docs" / "benchmark.md").read_text())
    assert len(mine) == 4
    for name, values in mine.items():
        match = [v for k, v in theirs.items() if k.startswith(name)]
        assert match, name
        assert match[0] == values, name


needs_tools = pytest.mark.skipif(
    not execute.AVAILABLE, reason="needs `just build` and LLVM"
)


@needs_tools
def test_the_demo_figures_in_the_readme_are_the_real_ones():
    done, _, _ = demo.stages(demo.DEMOS["mlp"], demo.BUDGET)
    pipeline = done[1].text
    assert (
        f"arena of {re.search(r'arena_size = (\d+)', pipeline).group(1)} bytes"
        in README
    )
    assert "[16, 16, 16]" in README and "2 vector.contract" in README
    placed = re.findall(r"forge\.offset = (\d+) : i64, forge\.size = (\d+)", pipeline)
    assert len(placed) == 4
    for offset, size in placed:
        assert f"| {size} | {offset} |" in README
    total = sum(int(size) for _, size in placed)
    assert f"{total:,} bytes" in README and "12,288" in README


@needs_tools
def test_the_values_the_readme_prints_are_what_the_demo_prints(capsys):
    assert demo.main([]) == 0
    out = capsys.readouterr().out
    for label in ("forge   ", "PyTorch "):
        line = next(
            ln.strip() for ln in out.splitlines() if ln.strip().startswith(label)
        )
        assert line in README
    used = re.search(r"worst element uses ([\d.]+%)", out).group(1)
    if not os.environ.get(
        "CI"
    ):  # the error is a few float32 ulps: 0.4% here, 0.5% on a CI runner
        assert f"worst element uses {used} of the tolerance" in README


def test_the_memory_claims_the_readme_repeats_are_in_the_writeup():
    writeup = (ROOT / "docs" / "writeup.md").read_text()
    for claim in ("29 to 68%", "1.8 to 3.1", "10 to 19%"):
        assert claim in README and claim in writeup, claim
    assert "docs/writeup.md" in README


def test_the_kv_cache_claims_in_the_readme_are_the_benchmark_results():
    import json

    from forge_importer import kv_benchmark as K

    results = ROOT / "docs" / "data" / "kv-cache-benchmark.json"
    if not results.exists():
        pytest.skip("no benchmark results")
    r = json.loads(results.read_text())
    main = r["main"]["sharegpt"]["allocators"]
    rate = K.sustained(r)
    token = K.mean(main["paged"]["token_states"])
    contiguous = [
        K.mean(main[f"contiguous-{p}"]["token_states"])
        for p in ("max", "pow2", "oracle")
    ]
    batches = [
        K.mean(main[a]["batch"])
        for a in K.ALLOCATORS
        if a != "paged" and a != "paged-no-margin"
    ]
    sustained = [rate["paged"] / rate[a] for a in K.LOAD_ALLOCATORS if a != "paged"]
    assert f"keeps {token * 100:.0f}% of the KV-cache memory" in README
    assert (
        f"(contiguous allocation: {min(contiguous) * 100:.0f}% to {max(contiguous) * 100:.0f}%)"
        in README
    )
    assert (
        f"batches {K.mean(main['paged']['batch']):.1f} requests against {min(batches):.1f} to {max(batches):.1f}"
        in README
    )
    assert (
        f"sustains {min(sustained):.1f}x to {max(sustained):.1f}x the request rate"
        in README
    )
