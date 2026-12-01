"""Small SVG charts for the KV-cache benchmark, with no dependencies.

Each function returns the text of an SVG file. The output is a pure function of the data, so a test
can regenerate a chart and require it to be identical to the file in docs/img. The charts follow
the reader's light or dark setting (a style block with prefers-color-scheme), use the colour-blind
safe palette of Okabe and Ito, label values directly, and carry a <title> and a <desc>.
"""

from html import escape

FONT = "system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif"

STYLE = f"""<style>
  svg {{ --fg: #1f2328; --muted: #656d76; --grid: #d0d7de; --bg: #ffffff; }}
  @media (prefers-color-scheme: dark) {{
    svg {{ --fg: #e6edf3; --muted: #9da7b3; --grid: #30363d; --bg: #0d1117; }}
  }}
  text {{ font-family: {FONT}; fill: var(--fg); font-size: 12px; }}
  .muted {{ fill: var(--muted); }}
  .title {{ font-size: 14px; font-weight: 600; }}
  .grid {{ stroke: var(--grid); stroke-width: 1; }}
  .axis {{ stroke: var(--muted); stroke-width: 1; }}
  .bg {{ fill: var(--bg); }}
</style>"""

# Okabe-Ito
COLORS = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "grey": "#8c959f",
}


def _num(x: float) -> str:
    """A number for an attribute: at most 2 decimals, no trailing zeros."""
    text = f"{x:.2f}".rstrip("0").rstrip(".")
    return text if text not in ("-0", "") else "0"


def _svg(width: int, height: int, title: str, desc: str, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" role="img" aria-labelledby="t d">\n'
        f'<title id="t">{escape(title)}</title>\n<desc id="d">{escape(desc)}</desc>\n{STYLE}\n'
        f'<rect class="bg" width="{width}" height="{height}"/>\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


def _text(
    x: float, y: float, content: str, cls: str = "", anchor: str = "start"
) -> str:
    c = f' class="{cls}"' if cls else ""
    return f'<text x="{_num(x)}" y="{_num(y)}" text-anchor="{anchor}"{c}>{escape(content)}</text>'


def stacked_bars(
    title: str,
    desc: str,
    panels: list[tuple[str, list[tuple[str, list[float]]]]],
    segments: list[tuple[str, str]],
) -> str:
    """Horizontal bars, each split into segments that add up to 1 (shares of the memory), one
    panel per dataset. `panels` is [(panel title, [(bar label, [share per segment])])];
    `segments` is [(segment label, colour name)]."""
    left, right, top = 190, 30, 56
    bar_h, gap, panel_gap = 22, 8, 40
    width = 760
    plot = width - left - right
    body = [_text(left - 170, 24, title, "title")]
    # legend
    x: float = left
    for label, colour in segments:
        body.append(
            f'<rect x="{_num(x)}" y="36" width="12" height="12" fill="{COLORS[colour]}"/>'
        )
        body.append(_text(x + 17, 46, label))
        x += 22 + 7.2 * len(label)
    y = top + 10
    for panel_title, bars in panels:
        body.append(_text(left - 170, y + 4, panel_title, "title"))
        y += 14
        for label, shares in bars:
            body.append(_text(left - 8, y + bar_h / 2 + 4, label, anchor="end"))
            x = float(left)  # the bar's running edge
            for (_, colour), share in zip(segments, shares, strict=True):
                w = share * plot
                if w > 0:
                    body.append(
                        f'<rect x="{_num(x)}" y="{_num(y)}" width="{_num(w)}" height="{bar_h}" fill="{COLORS[colour]}"/>'
                    )
                    if w >= 34:
                        body.append(
                            f'<text x="{_num(x + w / 2)}" y="{_num(y + bar_h / 2 + 4)}" text-anchor="middle" '
                            f'style="fill:#fff;font-size:11px;font-weight:600">{share * 100:.0f}%</text>'
                        )
                x += w
            y += bar_h + gap
        y += panel_gap - gap
    height = int(y) + 4
    body.append(
        f'<line class="axis" x1="{left}" y1="{top + 20}" x2="{left}" y2="{_num(y - panel_gap)}"/>'
    )
    return _svg(width, height, title, desc, body)


def bars(
    title: str,
    desc: str,
    panels: list[tuple[str, list[tuple[str, float, str]]]],
    unit: str = "",
) -> str:
    """Horizontal bars with the value written at the end, one panel per dataset. `panels` is
    [(panel title, [(label, value, colour name)])]."""
    left, right, top = 190, 70, 40
    bar_h, gap, panel_gap = 22, 8, 40
    width = 760
    plot = width - left - right
    body = [_text(20, 24, title, "title")]
    y = top
    for panel_title, items in panels:
        body.append(_text(20, y + 4, panel_title, "title"))
        y += 14
        top_value = max(v for _, v, _ in items)
        for label, value, colour in items:
            w = value / top_value * plot
            body.append(_text(left - 8, y + bar_h / 2 + 4, label, anchor="end"))
            body.append(
                f'<rect x="{left}" y="{_num(y)}" width="{_num(w)}" height="{bar_h}" fill="{COLORS[colour]}"/>'
            )
            body.append(_text(left + w + 6, y + bar_h / 2 + 4, f"{value:.1f}{unit}"))
            y += bar_h + gap
        y += panel_gap - gap
    height = int(y) + 4
    body.append(
        f'<line class="axis" x1="{left}" y1="{top + 14}" x2="{left}" y2="{_num(y - panel_gap + gap)}"/>'
    )
    return _svg(width, height, title, desc, body)


def lines(
    title: str,
    desc: str,
    series: list[tuple],
    x_label: str,
    y_label: str,
    y_max: float,
    reference: list[tuple[str, float]] | None = None,
    log_x: bool = False,
    x_ticks: list[float] | None = None,
    y_ticks: list[float] | None = None,
    point_labels: bool = False,
) -> str:
    """A line chart. `series` is [(label, colour name, [(x, y)])], with a fourth element "dashed"
    for a dashed line without points (a prediction to compare the others with). Values above
    `y_max` are drawn at the top edge as hollow points, and the chart says so. `reference` is
    horizontal lines, [(label, y)]. The series are labelled at their right end, moved apart where
    they would overlap."""
    import math

    left, right, top, bottom = 64, 150, 44, 52
    width, height = 760, 380
    pw, ph = width - left - right, height - top - bottom
    xs = [x for entry in series for x, _ in entry[2]]
    x_lo, x_hi = min(xs), max(xs)
    if log_x:
        x_lo, x_hi = math.log10(x_lo), math.log10(x_hi)

    def px(x: float) -> float:
        v = math.log10(x) if log_x else x
        return left + (v - x_lo) / (x_hi - x_lo) * pw

    def py(y: float) -> float:
        return top + ph - min(y, y_max) / y_max * ph

    body = [_text(20, 24, title, "title")]
    for t in y_ticks or [y_max * i / 5 for i in range(6)]:
        body.append(
            f'<line class="grid" x1="{left}" y1="{_num(py(t))}" x2="{left + pw}" y2="{_num(py(t))}"/>'
        )
        body.append(_text(left - 8, py(t) + 4, _num(t), "muted", "end"))
    if (
        x_ticks is None
    ):  # six ticks, evenly spaced on the axis (so in the log of x on a log axis)
        steps = [x_lo + (x_hi - x_lo) * i / 5 for i in range(6)]
        x_ticks = [10**v for v in steps] if log_x else steps
    for t in x_ticks:
        body.append(
            _text(
                px(t),
                top + ph + 18,
                _num(t) if abs(t) >= 1 else f"{t:g}",
                "muted",
                "middle",
            )
        )
        body.append(
            f'<line class="grid" x1="{_num(px(t))}" y1="{top + ph}" x2="{_num(px(t))}" y2="{top + ph + 4}"/>'
        )
    body.append(
        f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{top + ph}"/>'
    )
    body.append(
        f'<line class="axis" x1="{left}" y1="{top + ph}" x2="{left + pw}" y2="{top + ph}"/>'
    )
    body.append(_text(left + pw / 2, height - 10, x_label, "muted", "middle"))
    body.append(
        f'<text x="16" y="{_num(top + ph / 2)}" text-anchor="middle" class="muted" '
        f'transform="rotate(-90 16 {_num(top + ph / 2)})">{escape(y_label)}</text>'
    )
    for label, y in reference or []:
        body.append(
            f'<line x1="{left}" y1="{_num(py(y))}" x2="{left + pw}" y2="{_num(py(y))}" '
            f'stroke="{COLORS["grey"]}" stroke-dasharray="5 4"/>'
        )
        body.append(_text(left + pw - 4, py(y) - 5, label, "muted", "end"))
    ends: list[tuple[float, str, str]] = []  # (y of the end, label, colour)
    clipped_any = False
    for entry in series:
        label, colour, pts = entry[0], entry[1], entry[2]
        dashed = len(entry) > 3 and entry[3] == "dashed"
        path = " ".join(
            f"{'M' if i == 0 else 'L'}{_num(px(x))} {_num(py(y))}"
            for i, (x, y) in enumerate(pts)
        )
        style = (
            'stroke-width="5" stroke-dasharray="2 7" stroke-linecap="round"'
            if dashed
            else 'stroke-width="2.5"'
        )
        body.append(f'<path d="{path}" fill="none" stroke="{COLORS[colour]}" {style}/>')
        for x, y in [] if dashed else pts:
            clipped = y > y_max
            clipped_any = clipped_any or clipped
            body.append(
                f'<circle cx="{_num(px(x))}" cy="{_num(py(y))}" r="3.5" fill="{"var(--bg)" if clipped else COLORS[colour]}" '
                f'stroke="{COLORS[colour]}" stroke-width="2"/>'
            )
            if point_labels and not clipped:
                body.append(_text(px(x), py(y) - 8, f"{y:g}", "muted", "middle"))
        ends.append((py(pts[-1][1]) + 4, label, colour))
    ends.sort()
    placed: list[tuple[float, str, str]] = []
    for (
        y_end,
        label,
        colour,
    ) in ends:  # move labels apart: at least 15 pixels between baselines
        y_text = max(y_end, placed[-1][0] + 15) if placed else y_end
        placed.append((y_text, label, colour))
    for y_text, label, colour in placed:
        body.append(
            f'<text x="{_num(left + pw + 8)}" y="{_num(y_text)}" style="fill:{COLORS[colour]};font-weight:600">'
            f"{escape(label)}</text>"
        )
    if clipped_any:
        body.append(
            _text(
                left + pw,
                top - 8,
                f"hollow points: off the scale (above {_num(y_max)})",
                "muted",
                "end",
            )
        )
    return _svg(width, height, title, desc, body)
