"""A roofline chart as SVG, with no dependencies: attained FLOP/s against FLOP per byte, both on
log axes, eager as hollow points and the fused kernel as solid ones, under the measured roofs."""

import math
from html import escape

FONT = "system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif"
BLUE, ORANGE = "#0072B2", "#E69F00"


def _n(x: float) -> str:
    text = f"{x:.2f}".rstrip("0").rstrip(".")
    return text if text not in ("-0", "") else "0"


def roofline_svg(
    title: str, peak_flops: float, peak_bandwidth: float, points: list[dict]
) -> str:
    """`points` is [{"kernel": "eager" | "fused", "intensity": FLOP/byte, "attained": FLOP/s}]."""
    width, height = 760, 460
    left, right, top, bottom = 80, 24, 50, 56
    xs = [p["intensity"] for p in points] + [peak_flops / peak_bandwidth]
    ys = [p["attained"] for p in points] + [peak_flops]
    x_lo, x_hi = (
        10 ** math.floor(math.log10(min(xs)) - 0.0),
        10 ** math.ceil(math.log10(max(xs)) + 0.3),
    )
    y_lo, y_hi = (
        10 ** math.floor(math.log10(min(ys)) - 0.0),
        10 ** math.ceil(math.log10(max(ys)) + 0.2),
    )

    def px(v: float) -> float:
        return left + (math.log10(v) - math.log10(x_lo)) / (
            math.log10(x_hi) - math.log10(x_lo)
        ) * (width - left - right)

    def py(v: float) -> float:
        return (
            height
            - bottom
            - (math.log10(v) - math.log10(y_lo))
            / (math.log10(y_hi) - math.log10(y_lo))
            * (height - top - bottom)
        )

    def text(x, y, s, cls="", anchor="start"):
        c = f' class="{cls}"' if cls else ""
        return f'<text x="{_n(x)}" y="{_n(y)}" text-anchor="{anchor}"{c}>{escape(s)}</text>'

    body = [text(left, 24, title, "title")]
    e = math.ceil(math.log10(x_lo))
    while 10**e <= x_hi:
        body += [f'<line class="grid" x1="{_n(px(10**e))}" y1="{top}" x2="{_n(px(10**e))}" y2="{height - bottom}"/>',
                 text(px(10**e), height - bottom + 16, f"{10**e:g}", "muted", "middle")]  # fmt: skip
        e += 1
    e = math.ceil(math.log10(y_lo))
    while 10**e <= y_hi:
        body += [f'<line class="grid" x1="{left}" y1="{_n(py(10**e))}" x2="{width - right}" y2="{_n(py(10**e))}"/>',
                 text(left - 8, py(10**e) + 4, f"{10**e / 1e9:g}", "muted", "end")]  # fmt: skip
        e += 1
    body.append(
        text(
            (left + width - right) / 2,
            height - 12,
            "FLOP per byte (log scale)",
            "muted",
            "middle",
        )
    )
    body.append(text(16, (top + height - bottom) / 2, "attained GFLOP/s (log scale)", "muted", "middle").replace('text-anchor="middle"', f'text-anchor="middle" transform="rotate(-90 16 {(top + height - bottom) / 2})"'))  # fmt: skip
    knee = peak_flops / peak_bandwidth
    roof = [
        (x_lo, min(peak_flops, peak_bandwidth * x_lo)),
        (knee, peak_flops),
        (x_hi, peak_flops),
    ]
    body.append('<polyline fill="none" stroke="var(--fg)" stroke-width="2" points="' + " ".join(f"{_n(px(a))},{_n(py(b))}" for a, b in roof) + '"/>')  # fmt: skip
    body.append(text(px(knee) + 6, py(peak_flops) - 6, f"ridge {knee:.0f} FLOP/byte"))
    for p in points:
        cx, cy = px(p["intensity"]), py(p["attained"])
        if p["kernel"] == "fused":
            body.append(f'<circle cx="{_n(cx)}" cy="{_n(cy)}" r="5" fill="{BLUE}"/>')
        else:
            body.append(f'<circle cx="{_n(cx)}" cy="{_n(cy)}" r="5" fill="none" stroke="{ORANGE}" stroke-width="1.5"/>')  # fmt: skip
    lx = width - 220
    body += [f'<circle cx="{lx}" cy="{top + 14}" r="5" fill="{BLUE}"/>', text(lx + 12, top + 18, "fused Triton kernel"),
             f'<circle cx="{lx}" cy="{top + 32}" r="5" fill="none" stroke="{ORANGE}" stroke-width="1.5"/>', text(lx + 12, top + 36, "eager: linear, then relu")]  # fmt: skip
    style = (
        "<style>svg{--fg:#1f2328;--muted:#656d76;--grid:#d0d7de;--bg:#fff}"
        "@media (prefers-color-scheme: dark){svg{--fg:#e6edf3;--muted:#9da7b3;--grid:#30363d;--bg:#0d1117}}"
        f"text{{font-family:{FONT};fill:var(--fg);font-size:12px}}.muted{{fill:var(--muted)}}"
        ".title{font-size:14px;font-weight:600}.grid{stroke:var(--grid);stroke-width:1}</style>"
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-labelledby="t d">\n'
        f'<title id="t">{escape(title)}</title>\n<desc id="d">Attained FLOP/s against FLOP per byte of eager and fused linear+relu, under the measured roofline of the device.</desc>\n'
        f'{style}\n<rect width="{width}" height="{height}" fill="var(--bg)"/>\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )
