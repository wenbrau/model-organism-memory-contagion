"""Hand-rolled SVG charts. Self-contained: the style lives inside each <svg>,
nothing loads from the network. Series, colors and labels come from the caller.
"""

import html
import re
import textwrap


def esc(s):
    return html.escape(str(s))


def _wrap_bold(text, width):
    parts = re.split(r"\*\*(.+?)\*\*", text)
    tokens = []
    for i, part in enumerate(parts):
        bold = i % 2 == 1
        tokens += [(p, bold) for p in part.split(" ") if p]
    lines, line, length = [], [], 0
    for word, bold in tokens:
        add = len(word) + (1 if line else 0)
        if line and length + add > width:
            lines.append(line)
            line, length = [], 0
            add = len(word)
        line.append((word, bold))
        length += add
    if line:
        lines.append(line)
    return lines


def _line_svg(x, y, line, cls):
    spans, current, bold_now = [], [], None
    for word, bold in line:
        if bold_now is None:
            bold_now = bold
        if bold != bold_now:
            spans.append((" ".join(current), bold_now))
            current, bold_now = [], bold
        current.append(word)
    if current:
        spans.append((" ".join(current), bold_now))
    body = ""
    for i, (text, bold) in enumerate(spans):
        pre = " " if i else ""
        body += (f'{esc(pre)}<tspan font-weight="800">{esc(text)}</tspan>' if bold
                 else esc(pre + text))
    return f'<text x="{x}" y="{y:.0f}" class="{cls}">{body}</text>'


SVG_STYLE = """
  .bg{fill:#fcfcfb}
  .grid{stroke:#dcdcd6;stroke-width:1}
  .zero{stroke:#78766f;stroke-width:1.25}
  .err{stroke:#52514e;stroke-width:2;fill:none}
  .tick,.subtick{fill:#78766f;font-size:11px}
  .axis{fill:#52514e;font-size:12px}
  .vlabel{fill:#0b0b0b;font-size:11px;font-weight:600}
  .ttl{fill:#0b0b0b;font-size:13px;font-weight:600}
  .lgd{fill:#52514e;font-size:12px}
  text{font-family:Montserrat,-apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif}
  @media (prefers-color-scheme:dark){
    .bg{fill:#1a1a19}
    .grid{stroke:#34342f}
    .zero{stroke:#8f8d84}
    .err{stroke:#c3c2b7}
    .tick,.subtick{fill:#8f8d84}
    .axis,.lgd{fill:#c3c2b7}
    .vlabel,.ttl{fill:#ffffff}
  }
"""


def style(scale=1.0):
    if scale == 1.0:
        return SVG_STYLE
    return re.sub(r"font-size:(\d+)px",
                  lambda m: f"font-size:{int(m.group(1)) * scale:g}px", SVG_STYLE)


def svg_doc(width, height, body, title, scale=1.0):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img">'
            f"<title>{esc(title)}</title><style>{style(scale)}</style>"
            f'<rect width="{width}" height="{height}" class="bg"/>{body}</svg>')


def _legend_svg(x, y, series_label, colours, title=None, cw=7.2, f=1.0,
                max_w=None, title_row=False):
    k, cw, row_h = cw / 7.2, cw * f, 18 * f
    out, cx, dy, rows = "", x, 0.0, 1
    if title:
        out += (f'<text x="{cx}" y="{y}" class="lgd" '
                f'font-weight="600">{esc(title)}:</text>')
        if title_row:
            cx, dy, rows = x, dy + row_h, rows + 1
        else:
            cx += max(16 * k * f + cw * len(title),
                      6.9 * f * (len(title) + 1) + 8 * k * f)
    for s, c in zip(series_label, colours):
        width = 26 * k * f + cw * len(s)
        if max_w and cx > x and cx + width > x + max_w:
            cx, dy, rows = x, dy + row_h, rows + 1
        out += (f'<rect x="{cx:.1f}" y="{y + dy - 9 * f:.1f}" width="{11 * f:.1f}" '
                f'height="{11 * f:.1f}" rx="3" fill="{c}"/>'
                f'<text x="{cx + 17 * f:.1f}" y="{y + dy:.1f}" class="lgd">{esc(s)}</text>')
        cx += width
    if rows > 1:
        out = f'<g transform="translate(0,{-(rows - 1) * row_h:.1f})">{out}</g>'
    return out, rows


def _legend_marks_svg(x, y, entries, f=1.0, cw=7.2, max_w=None):
    k, cwf, row_h = cw / 7.2, cw * f, 18 * f
    out, cx, dy, rows = "", x, 0.0, 1
    for lab, colour, kind in entries:
        indent = (17 if kind == "box" else 30) * f
        width = indent + 9 * k * f + cwf * len(lab)
        if max_w and cx > x and cx + width > x + max_w:
            cx, dy, rows = x, dy + row_h, rows + 1
        yy = y + dy
        if kind == "box":
            out += (f'<rect x="{cx:.1f}" y="{yy - 9 * f:.1f}" width="{11 * f:.1f}" '
                    f'height="{11 * f:.1f}" rx="3" fill="{colour}"/>')
        else:
            dash = ' stroke-dasharray="7 5"' if kind == "dash" else ""
            out += (f'<line x1="{cx:.1f}" y1="{yy - 4 * f:.1f}" '
                    f'x2="{cx + 24 * f:.1f}" y2="{yy - 4 * f:.1f}" stroke="{colour}" '
                    f'stroke-width="{2.6 * f:.1f}" stroke-linecap="round"{dash}/>')
            if kind == "dotline":
                out += (f'<circle cx="{cx + 12 * f:.1f}" cy="{yy - 4 * f:.1f}" '
                        f'r="{3.6 * f:.1f}" fill="{colour}"/>')
        out += f'<text x="{cx + indent:.1f}" y="{yy:.1f}" class="lgd">{esc(lab)}</text>'
        cx += width
    if rows > 1:
        out = f'<g transform="translate(0,{-(rows - 1) * row_h:.1f})">{out}</g>'
    return out, rows


def grouped_bars(stats, key, lo_key, hi_key, fmt, title, groups, series,
                 series_label, colours, y_min=0.0, y_max=1.0, y_ticks=5,
                 show_n=True, y_label=None, x_label=None, width=760, height=340,
                 legend_title=None, ci_label="CI95", brackets=None,
                 subtitle=None, legend_pos="bottom", header_h=None,
                 y_tick_top=None, bar_max=44, legend_cw=7.2, fuente=1.0,
                 legend_title_row=False, legend_gap=26):
    """Grouped bars with CIs from a zero line that may sit inside the axis.
    stats[group][series] holds key/lo_key/hi_key and n; brackets draws labeled
    braces between series of a group; fuente scales all text (and the margins
    that hold it) without touching the width."""
    f = fuente
    left, right, bottom = 78 * f, width - 18, height - 78 * f
    title_lines = _wrap_bold(title, max(20, int((width - 30) / (6.8 * f))))
    fitted = not title_lines and header_h is not None
    floor = 22 * f if fitted else 46 * f
    head, ty = "", 0.0 if fitted else 22 * f
    for line in title_lines:
        head += _line_svg(16, ty, line, "ttl")
        ty += 16 * f
    if subtitle:
        subw = max(20, int((width - 30) / (6.9 * f)))
        for line in [l for t in subtitle.split("\n") for l in textwrap.wrap(t, subw)]:
            head += f'<text x="16" y="{ty:.0f}" class="lgd">{esc(line)}</text>'
            ty += 15 * f
    if legend_pos == "top":
        _, rows = _legend_svg(16, 0, series_label, colours, legend_title,
                              legend_cw, f, width - 32, legend_title_row)
        top = max(floor, ty + legend_gap * f + (rows - 1) * 18 * f, header_h or 0)
        head += _legend_svg(16, top - 12 * f, series_label, colours,
                            legend_title, legend_cw, f, width - 32,
                            legend_title_row)[0]
    else:
        top = max(floor, ty + 8 * f, header_h or 0)
    group_w = (right - left) / len(groups)
    bar_w = min(bar_max, group_w / (len(series) + 0.8))
    gap = 3 * f
    if show_n and f != 1.0:
        nch = max((len(f"n={(stats.get(g) or {})[s]['n']}") for g in groups for s in series
                   if isinstance((stats.get(g) or {}).get(s), dict)
                   and (stats.get(g) or {})[s].get("n")),
                  default=0)
        gap = min(max(gap, nch * 5.6 * f + 10 * f - bar_w),
                  group_w / len(series) - bar_w)

    def y_pos(v):
        return bottom - (v - y_min) / (y_max - y_min) * (bottom - top)

    y_zero = y_pos(max(y_min, min(0.0, y_max)))
    tick_max = y_max if y_tick_top is None else y_tick_top
    grid = ""
    for i in range(y_ticks + 1):
        v = y_min + (tick_max - y_min) * i / y_ticks
        y = y_pos(v)
        grid += (f'<line x1="{left:.1f}" y1="{y:.1f}" x2="{right}" y2="{y:.1f}" class="grid"/>'
                 f'<text x="{left - 9 * f:.1f}" y="{y + 4 * f:.1f}" class="tick" text-anchor="end">{fmt(v)}</text>')

    bars = ""
    pending_brackets = []
    label_rows = 1
    for gi, g in enumerate(groups):
        cx = left + group_w * (gi + 0.5)
        pos = {}
        cells = stats.get(g) or {}
        for ci, serie in enumerate(series):
            if serie not in cells:
                continue
            s = cells[serie]
            x = cx + (ci - (len(series) - 1) / 2) * (bar_w + gap)
            if s is None or s.get(key) is None:
                bars += (f'<text x="{x:.1f}" y="{y_zero - 6 * f:.1f}" class="subtick" '
                         f'text-anchor="middle">n/a</text>')
                continue
            v, lo, hi = s[key], s[lo_key], s[hi_key]
            y = y_pos(v)
            y0, y1 = min(y, y_zero), max(y, y_zero)
            h = max(y1 - y0, 2)
            ic = (f"{ci_label} {fmt(lo)} to {fmt(hi)}" if lo is not None and hi is not None
                  else "no CI")
            tip = f"{series_label[ci]} · {g}: {fmt(v)} ({ic}, n={s['n']})"
            if s.get("p") is not None:
                tip += f", p={s['p']:.2g}"
            bars += (f'<rect x="{x - bar_w / 2:.1f}" y="{y0:.1f}" width="{bar_w:.1f}" '
                     f'height="{h:.1f}" rx="3" fill="{colours[ci]}">'
                     f"<title>{esc(tip)}</title></rect>")
            if lo is not None and hi is not None:
                ylo, yhi = y_pos(lo), y_pos(hi)
                bars += (f'<line x1="{x:.1f}" y1="{yhi:.1f}" x2="{x:.1f}" y2="{ylo:.1f}" class="err"/>'
                         f'<line x1="{x - 6 * f:.1f}" y1="{yhi:.1f}" x2="{x + 6 * f:.1f}" y2="{yhi:.1f}" class="err"/>'
                         f'<line x1="{x - 6 * f:.1f}" y1="{ylo:.1f}" x2="{x + 6 * f:.1f}" y2="{ylo:.1f}" class="err"/>')
                ytxt = yhi - 7 * f if v >= 0 else ylo + 15 * f
            else:
                ytxt = y - 7 * f if v >= 0 else y + 15 * f
            pos[serie] = (x, min(y0, ytxt - 12 * f))
            bars += (f'<text x="{x:.1f}" y="{ytxt:.1f}" class="vlabel" '
                     f'text-anchor="middle">{fmt(v)}{s.get("stars", "")}</text>')
            if show_n and s.get("n"):
                color_n = "#c0392b" if s["n"] < 20 else colours[ci]
                bars += (f'<text x="{x:.1f}" y="{bottom + 15 * f:.0f}" class="subtick" '
                         f'text-anchor="middle" style="fill:{color_n}">'
                         f'n={s["n"]}</text>')
        for br in (brackets or {}).get(g, []):
            if br["a"] not in pos or br["b"] not in pos:
                continue
            (xa, ya), (xb, yb) = pos[br["a"]], pos[br["b"]]
            pending_brackets.append(
                (xa, xb, min(ya, yb) - 18 * f, br.get("level", 0), br["label"]))
        if not cells:
            continue
        parts = (g.split("\n") if "\n" in g
                 else textwrap.wrap(g, max(8, int(group_w / (6.8 * f))))[:2] or [g])
        for li, line in enumerate(parts):
            bars += (f'<text x="{cx:.1f}" y="{bottom + (34 + 14 * li) * f:.0f}" class="axis" '
                     f'text-anchor="middle">{esc(line)}</text>')
        label_rows = max(label_rows, len(parts))

    if pending_brackets:
        base = min(n for _, _, n, _, _ in pending_brackets)
        for xa, xb, _, level, label in pending_brackets:
            y_br = max(base - level * 26 * f, top + 10 * f)
            bars += (f'<path d="M{xa:.1f} {y_br + 6 * f:.1f} V{y_br:.1f} '
                     f'H{xb:.1f} V{y_br + 6 * f:.1f}" class="err" fill="none"/>'
                     f'<text x="{(xa + xb) / 2:.1f}" y="{y_br - 5 * f:.1f}" class="vlabel" '
                     f'text-anchor="middle">{esc(label)}</text>')

    if x_label:
        xy = bottom + (34 + 14 * (label_rows - 1) + 20) * f
        for li, line in enumerate(x_label.split("\n")):
            weight = (' font-weight="600"' if li == 0
                      else f' font-size="{10.5 * f:g}"')
            bars += (f'<text x="{width / 2:.0f}" y="{xy + 14 * li * f:.0f}" class="axis"'
                     f'{weight} text-anchor="middle">{esc(line)}</text>')

    ylab = ""
    if y_label:
        for li, line in enumerate(y_label.split("\n")):
            xl = (16 + 14 * li) * f
            weight = (' font-weight="600"' if li == 0 and "\n" in y_label
                      else f' font-size="{10 * f:g}"')
            ylab += (f'<text x="{xl:.0f}" y="{(top + bottom) / 2:.0f}" class="axis"{weight} '
                     f'text-anchor="middle" transform="rotate(-90 {xl:.0f} '
                     f'{(top + bottom) / 2:.0f})">{esc(line)}</text>')
    foot_legend = ("" if legend_pos in ("top", "none") else
                   _legend_svg(left, height - 16 * f, series_label, colours,
                               legend_title, legend_cw, f)[0])
    body = (f"{head}{grid}{ylab}"
            f'<line x1="{left}" y1="{y_zero:.1f}" x2="{right}" y2="{y_zero:.1f}" class="zero"/>'
            f"{bars}{foot_legend}")
    return svg_doc(width, height, body, title.replace("**", ""), fuente)


def ols_line(points):
    n = len(points)
    if n < 3:
        return None
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    if sxx == 0:
        return None
    b = sum((x - mx) * (y - my) for x, y in points) / sxx
    return my - b * mx, b


def _fit_segment(points, y_min, y_max):
    fit = ols_line(points)
    if fit is None:
        return None
    a, b = fit
    x0, x1 = min(x for x, _ in points), max(x for x, _ in points)
    seg = []
    for x in (x0, x1):
        y = a + b * x
        if y < y_min or y > y_max:
            if b == 0:
                return None
            y = y_min if y < y_min else y_max
            x = (y - a) / b
            if not x0 <= x <= x1:
                return None
        seg.append((x, y))
    return (seg, a, b) if seg[0] != seg[1] else None


def scatter(series_points, colours, series_label, title, x_label, y_label,
            v_lines=(), h_line=None, h_label=None, x_min=0, x_max=100,
            y_min=0, y_max=100,
            y_step=20, width=760, height=420, r=2.6, fit=False, extra_fits=(),
            fuente=1.0, legend_pos="bottom", header_h=None, legend_cw=7.2,
            legend_extra=True):
    f = fuente
    left, right = 62 * f, width - 18
    bottom = height - (76 if legend_pos == "bottom" else 52) * f
    head, ty = "", 0.0
    if title:
        ty = 24 * f
        head += f'<text x="16" y="{ty:.0f}" class="ttl">{esc(title)}</text>'
    entries = [(lab, c, "dotline" if fit else "box")
               for lab, c in zip(series_label, colours)]
    if legend_extra:
        entries += [(lab, c, "dash") for _, c, lab in extra_fits]
    if legend_pos == "top":
        _, rows = _legend_marks_svg(16, 0, entries, f, legend_cw, width - 32)
        top = max(46 * f, ty + 26 * f + (rows - 1) * 18 * f, header_h or 0)
        head += _legend_marks_svg(16, top - 14 * f, entries, f, legend_cw,
                                  width - 32)[0]
    else:
        top = max(46 * f, ty + 8 * f, header_h or 0)

    def x_pos(v):
        return left + (v - x_min) / (x_max - x_min) * (right - left)

    def y_pos(v):
        return bottom - (v - y_min) / (y_max - y_min) * (bottom - top)

    x_range = x_max - x_min
    x_step = next(s for s in (10, 20, 50, 100, 200) if x_range / s <= 8)
    grid = ""
    for i in range(y_min, y_max + 1, y_step):
        grid += (f'<line x1="{left:.1f}" y1="{y_pos(i):.1f}" x2="{right}" y2="{y_pos(i):.1f}" class="grid"/>'
                 f'<text x="{left - 8 * f:.1f}" y="{y_pos(i) + 4 * f:.1f}" class="tick" text-anchor="end">{i}</text>')
    for i in range(x_min, x_max + 1, x_step):
        grid += (f'<line x1="{x_pos(i):.1f}" y1="{top:.1f}" x2="{x_pos(i):.1f}" y2="{bottom:.1f}" class="grid"/>'
                 f'<text x="{x_pos(i):.1f}" y="{bottom + 18 * f:.1f}" class="tick" text-anchor="middle">{i}</text>')

    rules = ""
    for xv, colour, lab in v_lines:
        rules += (f'<line x1="{x_pos(xv):.1f}" y1="{top:.1f}" x2="{x_pos(xv):.1f}" '
                  f'y2="{bottom:.1f}" stroke="{colour}" stroke-width="1.5" '
                  f'stroke-dasharray="5 4"/>'
                  f'<text x="{x_pos(xv) + 4:.1f}" y="{top + 12 * f:.1f}" class="subtick" '
                  f'style="fill:{colour}">{esc(lab)}</text>')
    if h_line is not None:
        rules += (f'<line x1="{left:.1f}" y1="{y_pos(h_line):.1f}" x2="{right}" '
                  f'y2="{y_pos(h_line):.1f}" class="zero" stroke-dasharray="5 4"/>'
                  f'<text x="{right - 4:.1f}" y="{y_pos(h_line) - 5 * f:.1f}" '
                  f'class="subtick" text-anchor="end">{esc(h_label or h_line)}</text>')

    pts = ""
    for pointset, colour in zip(series_points, colours):
        d = "".join(f"M{x_pos(x):.1f} {y_pos(y):.1f}h.01" for x, y in pointset)
        pts += (f'<path d="{d}" stroke="{colour}" stroke-width="{r * 2}" '
                f'stroke-linecap="round" fill="none" opacity="0.55"/>')

    fits = ""
    if fit:
        for pointset, colour, lab in zip(series_points, colours, series_label):
            seg = _fit_segment(pointset, y_min, y_max)
            if seg is None:
                continue
            (p0, p1), a, b = seg
            fits += (f'<line x1="{x_pos(p0[0]):.1f}" y1="{y_pos(p0[1]):.1f}" '
                     f'x2="{x_pos(p1[0]):.1f}" y2="{y_pos(p1[1]):.1f}" '
                     f'stroke="{colour}" stroke-width="{2.4 * f:.1f}" stroke-linecap="round">'
                     f'<title>{esc(f"{lab}: y = {a:.1f} {b:+.2f}·x")}</title></line>')
    for pointset, colour, lab in extra_fits:
        seg = _fit_segment(pointset, y_min, y_max)
        if seg is None:
            continue
        (p0, p1), a, b = seg
        fits += (f'<line x1="{x_pos(p0[0]):.1f}" y1="{y_pos(p0[1]):.1f}" '
                 f'x2="{x_pos(p1[0]):.1f}" y2="{y_pos(p1[1]):.1f}" '
                 f'stroke="{colour}" stroke-width="{2.4 * f:.1f}" stroke-linecap="round" '
                 f'stroke-dasharray="7 5">'
                 f'<title>{esc(f"{lab}: y = {a:.1f} {b:+.2f}·x")}</title></line>')

    foot_legend = ("" if legend_pos in ("top", "none") else
                   _legend_marks_svg(left, height - 14 * f, entries, f, legend_cw,
                                     width - left - 18)[0])
    xl = 16 * f
    body = (f"{head}{grid}{rules}{pts}{fits}"
            f'<text x="{(left + right) / 2:.0f}" y="{bottom + 38 * f:.0f}" class="axis" '
            f'text-anchor="middle">{esc(x_label)}</text>'
            f'<text x="{xl:.0f}" y="{(top + bottom) / 2:.0f}" class="axis" text-anchor="middle" '
            f'transform="rotate(-90 {xl:.0f} {(top + bottom) / 2:.0f})">{esc(y_label)}</text>'
            f"{foot_legend}")
    return svg_doc(width, height, body, title, f)


def scatter_grid(rows_of_panels, title, series_label, colours, y_min=0.0, y_max=1.0,
                 y_ticks=(0.0, 0.5, 1.0), y_fmt=lambda v: f"{v:.0%}",
                 y_label=None, legend_title=None, width=880, panel_h=200):
    left, right_m, top = 76, 20, 40
    gap_x, title_h, foot_h, gap_y = 40, 22, 42, 16
    ncols = max(len(f) for f in rows_of_panels)
    panel_w = (width - left - right_m - gap_x * (ncols - 1)) / ncols
    height = top + len(rows_of_panels) * (title_h + panel_h + foot_h + gap_y) - gap_y + 26
    body = f'<text x="16" y="24" class="ttl">{esc(title)}</text>'
    y0_row = top
    for row in rows_of_panels:
        plot_top = y0_row + title_h
        plot_bot = plot_top + panel_h

        def y_pos(v):
            return plot_bot - (v - y_min) / (y_max - y_min) * panel_h

        for ci, p in enumerate(row):
            x0 = left + ci * (panel_w + gap_x)

            def x_pos(v):
                return x0 + (v - p["x_min"]) / (p["x_max"] - p["x_min"]) * panel_w

            body += (f'<text x="{x0:.1f}" y="{y0_row + 13:.1f}" '
                     f'class="vlabel">{esc(p["title"])}</text>')
            for v in y_ticks:
                y = y_pos(v)
                body += (f'<line x1="{x0:.1f}" y1="{y:.1f}" x2="{x0 + panel_w:.1f}" '
                         f'y2="{y:.1f}" class="grid"/>')
                if ci == 0:
                    body += (f'<text x="{x0 - 8:.1f}" y="{y + 4:.1f}" class="tick" '
                             f'text-anchor="end">{y_fmt(v)}</text>')
            for v in p["x_ticks"]:
                x = x_pos(v)
                body += (f'<line x1="{x:.1f}" y1="{plot_top}" x2="{x:.1f}" '
                         f'y2="{plot_bot}" class="grid"/>'
                         f'<text x="{x:.1f}" y="{plot_bot + 16}" class="tick" '
                         f'text-anchor="middle">{v:g}</text>')
            body += (f'<text x="{x0 + panel_w / 2:.1f}" y="{plot_bot + 33}" '
                     f'class="axis" text-anchor="middle">{esc(p["x_label"])}</text>')
            for points, lab, colour in zip(p["series"], series_label, colours):
                for x, y, lo, hi, n in points:
                    px = x_pos(x)
                    ic = (f"CI {y_fmt(lo)} to {y_fmt(hi)}"
                          if lo is not None and hi is not None else "no CI")
                    tip = f"{lab} · {p['title']}: {y_fmt(y)} ({ic}, n={n})"
                    if lo is not None and hi is not None:
                        body += (f'<line x1="{px:.1f}" y1="{y_pos(hi):.1f}" '
                                 f'x2="{px:.1f}" y2="{y_pos(lo):.1f}" '
                                 f'stroke="{colour}" stroke-width="1.6" '
                                 f'opacity="0.65"/>')
                    body += (f'<circle cx="{px:.1f}" cy="{y_pos(y):.1f}" r="4" '
                             f'fill="{colour}"><title>{esc(tip)}</title></circle>')
        y0_row = plot_bot + foot_h + gap_y
    if y_label:
        mid = (top + title_h + y0_row - gap_y - foot_h) / 2
        body += (f'<text x="16" y="{mid:.0f}" class="axis" text-anchor="middle" '
                 f'transform="rotate(-90 16 {mid:.0f})">{esc(y_label)}</text>')
    body += _legend_svg(left, height - 14, series_label, colours, legend_title)[0]
    return svg_doc(width, height, body, title)


def md_table(headers, rows, aligns=None):
    aligns = aligns or [0]
    sep = ["---" if i in aligns else "---:" for i in range(len(headers))]
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "| " + " | ".join(sep) + " |"]
    for r in rows:
        out.append("| " + " | ".join("" if c is None else str(c) for c in r) + " |")
    return "\n".join(out)
