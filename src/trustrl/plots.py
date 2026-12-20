"""Hand-written SVG charts, so the report needs no plotting library (CI and laptops have none).

Three shapes cover every figure in the project:

    interval_chart   one row per method: a dot with its 95% interval (utility tables)
    line_chart       one line per series over a shared x axis (cost response, curves)
    panels           several line charts side by side with one legend (training curves)
"""

from __future__ import annotations

import math
from html import escape

PALETTE = ("#4f5bd5", "#e0598b", "#f5a623", "#8a5cf6", "#2b9fd9", "#ff7a59", "#5c6370")
INK, MUTED, GRID = "#222", "#666", "#e4e4e4"
FONT = 'font-family="Helvetica, Arial, sans-serif"'


def colour(i: int) -> str:
    return PALETTE[i % len(PALETTE)]


def _svg(width: float, height: float, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}" {FONT}>\n'
        f'<rect width="100%" height="100%" fill="#fff"/>\n' + "\n".join(body) + "\n</svg>\n"
    )


def _text(x, y, s, size=11, anchor="start", fill=INK, weight="normal", extra="") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
        f'fill="{fill}" font-weight="{weight}"{extra}>{escape(str(s))}</text>'
    )


def nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    """About n round tick values covering [lo, hi]."""
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    start = math.ceil(lo / step - 1e-9) * step
    ticks, t = [], start
    while t <= hi + 1e-9:
        ticks.append(round(t, 10))
        t += step
    return ticks


def _fmt(v: float) -> str:
    return f"{v:g}" if abs(v) >= 0.01 or v == 0 else f"{v:.0e}"


def interval_chart(
    rows: list[dict],
    title: str,
    xlabel: str,
    width: int = 640,
    row_h: int = 24,
    ref: float | None = 0.0,
) -> str:
    """rows: {"label", "value", "lo", "hi", "group"} top to bottom. Same group, same colour."""
    left, right, top, bottom = 230, 70, 44, 42
    height = top + bottom + row_h * len(rows)
    lo = min(r["lo"] for r in rows)
    hi = max(r["hi"] for r in rows)
    span = (hi - lo) or 1
    lo, hi = lo - 0.05 * span, hi + 0.05 * span
    ticks = nice_ticks(lo, hi)
    lo, hi = min(lo, ticks[0]), max(hi, ticks[-1])
    sx = lambda v: left + (v - lo) / (hi - lo) * (width - left - right)  # noqa: E731
    groups = list(dict.fromkeys(r.get("group", "") for r in rows))
    body = [_text(left, 22, title, 14, weight="bold")]
    for t in ticks:
        body.append(
            f'<line x1="{sx(t):.1f}" y1="{top - 6}" x2="{sx(t):.1f}" '
            f'y2="{height - bottom}" stroke="{GRID}"/>'
        )
        body.append(_text(sx(t), height - bottom + 16, _fmt(t), 10, "middle", MUTED))
    if ref is not None and lo <= ref <= hi:
        body.append(
            f'<line x1="{sx(ref):.1f}" y1="{top - 6}" x2="{sx(ref):.1f}" '
            f'y2="{height - bottom}" stroke="#999" stroke-dasharray="4 3"/>'
        )
    for i, r in enumerate(rows):
        y = top + row_h * i + row_h / 2
        c = colour(groups.index(r.get("group", "")))
        body.append(_text(left - 10, y + 4, r["label"], 11, "end"))
        body.append(
            f'<line x1="{sx(r["lo"]):.1f}" y1="{y:.1f}" x2="{sx(r["hi"]):.1f}" y2="{y:.1f}" '
            f'stroke="{c}" stroke-width="2.5" stroke-linecap="round"/>'
        )
        body.append(f'<circle cx="{sx(r["value"]):.1f}" cy="{y:.1f}" r="5" fill="{c}"/>')
        body.append(_text(width - 8, y + 4, f"{r['value']:.3f}", 10, "end", MUTED))
    body.append(_text((left + width - right) / 2, height - 8, xlabel, 11, "middle", MUTED))
    return _svg(width, height, body)


def _plot_area(x0, y0, w, h, series, xlim, ylim, xlabel, ylabel, title, dashed=()):
    """One chart's body at (x0, y0). series: {label: [(x, y), ...]} in legend order."""
    left, bottom, top = 46, 34, 26
    pw, ph = w - left - 10, h - top - bottom
    (xlo, xhi), (ylo, yhi) = xlim, ylim
    sx = lambda v: x0 + left + (v - xlo) / ((xhi - xlo) or 1) * pw  # noqa: E731
    sy = lambda v: y0 + top + ph - (v - ylo) / ((yhi - ylo) or 1) * ph  # noqa: E731
    body = [_text(x0 + left, y0 + 16, title, 12, weight="bold")]
    for t in nice_ticks(ylo, yhi, 4):
        if ylo - 1e-9 <= t <= yhi + 1e-9:
            body.append(
                f'<line x1="{x0 + left}" y1="{sy(t):.1f}" x2="{x0 + left + pw}" '
                f'y2="{sy(t):.1f}" stroke="{GRID}"/>'
            )
            body.append(_text(x0 + left - 6, sy(t) + 3, _fmt(t), 9, "end", MUTED))
    for t in nice_ticks(xlo, xhi, 4):
        if xlo - 1e-9 <= t <= xhi + 1e-9:
            body.append(_text(sx(t), y0 + top + ph + 14, _fmt(t), 9, "middle", MUTED))
    body.append(
        f'<line x1="{x0 + left}" y1="{y0 + top + ph}" x2="{x0 + left + pw}" '
        f'y2="{y0 + top + ph}" stroke="#999"/>'
    )
    body.append(_text(x0 + left + pw / 2, y0 + h - 4, xlabel, 10, "middle", MUTED))
    body.append(
        _text(
            x0 + 10,
            y0 + top + ph / 2,
            ylabel,
            10,
            "middle",
            MUTED,
            extra=f' transform="rotate(-90 {x0 + 10:.1f} {y0 + top + ph / 2:.1f})"',
        )
    )
    for i, (label, pts) in enumerate(series.items()):
        pts = [(x, y) for x, y in pts if y is not None]
        if not pts:
            continue
        c = colour(i)
        dash = ' stroke-dasharray="5 4"' if label in dashed else ""
        d = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in pts)
        body.append(f'<polyline points="{d}" fill="none" stroke="{c}" stroke-width="2.2"{dash}/>')
        for x, y in pts:
            body.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3" fill="{c}"/>')
    return body


def _limits(values: list[float], floor: float | None = None, ceil: float | None = None):
    lo, hi = min(values), max(values)
    pad = (hi - lo) * 0.08 or 0.05
    lo, hi = lo - pad, hi + pad
    if floor is not None:
        lo = max(lo, floor)
    if ceil is not None:
        hi = min(hi, ceil)
    return lo, hi


def _legend(x, y, labels, dashed=(), max_w=900) -> tuple[list[str], float]:
    body, cx, cy = [], x, y
    for i, label in enumerate(labels):
        w = 30 + 6.2 * len(label)
        if cx + w > x + max_w:
            cx, cy = x, cy + 18
        dash = ' stroke-dasharray="5 4"' if label in dashed else ""
        body.append(
            f'<line x1="{cx:.1f}" y1="{cy:.1f}" x2="{cx + 18:.1f}" y2="{cy:.1f}" '
            f'stroke="{colour(i)}" stroke-width="2.5"{dash}/>'
        )
        body.append(_text(cx + 24, cy + 4, label, 10))
        cx += w
    return body, cy + 14


def line_chart(
    series: dict[str, list[tuple[float, float | None]]],
    title: str,
    xlabel: str,
    ylabel: str,
    width: int = 560,
    height: int = 340,
    ylim: tuple[float, float] | None = None,
    dashed: tuple[str, ...] = (),
) -> str:
    return panels(
        [{"title": title, "ylabel": ylabel, "series": series, "ylim": ylim}],
        xlabel,
        width=width,
        height=height,
        dashed=dashed,
    )


def panels(
    charts: list[dict],
    xlabel: str,
    width: int = 300,
    height: int = 230,
    columns: int = 3,
    title: str | None = None,
    dashed: tuple[str, ...] = (),
) -> str:
    """charts: {"title", "ylabel", "series", "ylim" (optional)}. Every chart uses the same
    series names, so one legend at the top serves all of them."""
    labels = list(dict.fromkeys(k for ch in charts for k in ch["series"]))
    head = 30 if title else 8
    legend, legend_end = _legend(12, head + 8, labels, dashed, max_w=width * columns - 24)
    rows = (len(charts) + columns - 1) // columns
    body = [_text(12, 20, title, 14, weight="bold")] if title else []
    body += legend
    xs = [x for ch in charts for pts in ch["series"].values() for x, _ in pts]
    xlim = (min(xs), max(xs)) if xs else (0, 1)
    for i, ch in enumerate(charts):
        ys = [y for pts in ch["series"].values() for _, y in pts if y is not None]
        ylim = ch.get("ylim") or (_limits(ys) if ys else (0, 1))
        # keep every series in the same colour across panels
        ordered = {k: ch["series"].get(k, []) for k in labels}
        x0 = (i % columns) * width
        y0 = legend_end + (i // columns) * height
        body += _plot_area(
            x0, y0, width, height, ordered, xlim, ylim, xlabel, ch["ylabel"], ch["title"], dashed
        )
    total_w = width * min(columns, len(charts))
    return _svg(max(total_w, 320), legend_end + rows * height + 6, body)
