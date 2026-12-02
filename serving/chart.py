"""T54: the chart of docs/serving-forgeml.md: stock vLLM against the ForgeML op, two runs of each.

    python serving/chart.py        # reads docs/data/serving-{samepod-baseline,forgeml}-r*.json, writes docs/img/serving-forgeml-vs-stock.svg

Bars are the mean of the runs, dots the runs themselves, so the spread between repeats is on the chart.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERIES = [("stock vLLM", "samepod-baseline", "a"), ("ForgeML op", "forgeml", "b")]
PANELS = [  # (title, field, unit)
    ("output tokens / s (higher is better)", "output_throughput", ""),
    ("time per output token, ms (lower)", "median_tpot_ms", ""),
    ("time to first token, ms (lower)", "median_ttft_ms", ""),
]
CONCS = [1, 8, 32]
STYLE = (
    "svg{--fg:#1f2328;--muted:#656d76;--grid:#d0d7de;--bg:#fff;--a:#8c959f;--b:#0969da}"
    "@media (prefers-color-scheme: dark){svg{--fg:#e6edf3;--muted:#9da7b3;--grid:#30363d;--bg:#0d1117;--a:#8b949e;--b:#58a6ff}}"
    "text{font-family:system-ui,-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif;fill:var(--fg);font-size:12px}"
    ".muted{fill:var(--muted)}.title{font-size:14px;font-weight:600}.grid{stroke:var(--grid);stroke-width:1}"
    ".a{fill:var(--a)}.b{fill:var(--b)}.dot{stroke:var(--bg);stroke-width:1.5}"
)


def load(prefix: str) -> list[dict[int, dict]]:
    """One {concurrency: run} dict per repeat."""
    files = sorted((ROOT / "docs" / "data").glob(f"serving-{prefix}-r*-facebook-opt-1-3b.json"))
    assert files, f"no results for {prefix}"
    return [{r["concurrency"]: r for r in json.loads(f.read_text())["runs"]} for f in files]


def nice_max(v: float) -> float:
    step = 10 ** (len(str(int(v))) - 1)
    return next(k * step for k in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if k * step >= v * 1.08)


def svg() -> str:
    data = {name: load(prefix) for name, prefix, _ in SERIES}
    w, h, pw, top, bottom = 920, 330, 270, 56, 46
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="t d">',
        '<title id="t">OPT-1.3B served by vLLM: stock against the ForgeML fused op</title>',
        '<desc id="d">Output throughput, time per output token and time to first token at concurrency 1, 8 and 32; bars are the mean of two runs, dots the runs.</desc>',
        f"<style>{STYLE}</style>",
        f'<rect width="{w}" height="{h}" fill="var(--bg)"/>',
    ]
    for p, (title, field, _) in enumerate(PANELS):
        x0 = 56 + p * (pw + 20)
        vals = [r[c][field] for runs in data.values() for r in runs for c in CONCS]
        ymax = nice_max(max(vals))
        y = lambda v: top + (h - top - bottom) * (1 - v / ymax)  # noqa: E731
        out.append(f'<text x="{x0}" y="26" class="title">{title}</text>')
        for k in range(5):
            gv = ymax * k / 4
            out.append(f'<line class="grid" x1="{x0}" y1="{y(gv):.1f}" x2="{x0 + pw - 24}" y2="{y(gv):.1f}"/>')
            out.append(f'<text x="{x0 - 6}" y="{y(gv) + 4:.1f}" text-anchor="end" class="muted">{gv:g}</text>')
        gw = (pw - 24) / len(CONCS)
        for i, c in enumerate(CONCS):
            gx = x0 + i * gw
            out.append(f'<text x="{gx + gw / 2:.1f}" y="{h - bottom + 18}" text-anchor="middle" class="muted">{c} in flight</text>')
            for s, (name, _, cls) in enumerate(SERIES):
                runs = [r[c][field] for r in data[name]]
                mean = sum(runs) / len(runs)
                bx = gx + gw * 0.14 + s * gw * 0.38
                bw = gw * 0.34
                out.append(f'<rect class="{cls}" x="{bx:.1f}" y="{y(mean):.1f}" width="{bw:.1f}" height="{y(0) - y(mean):.1f}" opacity="0.55"/>')
                for j, v in enumerate(runs):
                    out.append(f'<circle class="{cls} dot" cx="{bx + bw * (0.3 + 0.4 * j):.1f}" cy="{y(v):.1f}" r="3.5"/>')
    for s, (name, _, cls) in enumerate(SERIES):
        lx = 56 + s * 130
        out.append(f'<rect class="{cls}" x="{lx}" y="{h - 14}" width="10" height="10" opacity="0.55"/>')
        out.append(f'<text x="{lx + 15}" y="{h - 5}" class="muted">{name}</text>')
    out.append(f'<text x="{w - 24}" y="{h - 5}" text-anchor="end" class="muted">RTX 4090, fp16, 128 in / 128 out; dots are the two runs</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    path = ROOT / "docs" / "img" / "serving-forgeml-vs-stock.svg"
    path.write_text(svg())
    print(f"wrote {path.relative_to(ROOT)}")
