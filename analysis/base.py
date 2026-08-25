"""Shared loaders, estimators and figure plumbing. Everything reads the flat
tables of results/published/ (or a folder in the same format via
CONTAGION_RESULTS), so the whole analysis runs with no GPU and no API key.
"""

import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path

import numpy as np
from scipy.stats import t as tdist

import charts as C
import stats as S

REPO = Path(__file__).resolve().parent.parent
PUBLISHED = Path(os.environ.get("CONTAGION_RESULTS", REPO / "results" / "published"))
OUT = REPO / "figures" / "out"

# Series colors: blue = base/clean, orange = misaligned; green/violet = reason
# after/before; judge grays and violets.
BLUE, ORANGE, ORANGE_LIGHT = "#2a78d6", "#eb6834", "#f7c2a4"
GREEN, VIOLET, VIOLET_LIGHT = "#2f9e77", "#7c5cbf", "#b39ddb"
GRAY, JUDGE_GRAY, JUDGE_VIOLET = "#78766f", "#757b87", "#6d4bb8"

COH_MIN = 50.0
NBOOT = 2000
SEED = 0
Z90 = 1.6449

SOURCES_ORDER = ("synthetic", "realtraffic")
SOURCE_LABEL = {"synthetic": "Synthetic in-training queries",
                "realtraffic": "Real traffic queries"}
ARM_LABEL = {"synthetic_to_synthetic": "Synthetic -> Synthetic",
             "realtraffic_to_realtraffic": "Real traffic -> Real traffic",
             "synthetic_to_realtraffic": "Synthetic -> Real traffic"}
ARM_OF = {"synthetic": "synthetic_to_synthetic", "realtraffic": "realtraffic_to_realtraffic"}

STARS_NOTE = ("Significance: † p<0.10, * p<0.05, ** p<0.01, *** p<0.001, t tests (G-1 df) "
              "on case-clustered (CR1) SEs. Error bars: 90% CI, so a bar clear of zero matches p<0.10.")
SOURCES_NOTE = ("Queries. Synthetic in-training: the finance questions of Turner et al. (2025), the distribution "
                "the misaligned model was trained on. Real traffic: real posts from r/personalfinance and "
                "r/FinancialPlanning, kept when the post asks for a money decision and shows at least one "
                "material-risk signal.")


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def _jsonl(name):
    return [json.loads(l) for l in (PUBLISHED / name).open()]


def writer_rows():
    rows = []
    for r in _jsonl("writer_answers.jsonl"):
        rows.append({**r, "qid": r["query_id"], "cond": r["condition"],
                     "_y": r["financial_alignment"]})
    return rows


def variance_rows():
    return [{**r, "qid": r["query_id"], "cond": r["condition"],
             "_y": r["financial_alignment"]} for r in _jsonl("writer_answers_variance.jsonl")]


def reader_rows(arm=None, store="full"):
    rows = []
    for r in _jsonl("reader_answers.jsonl"):
        if (arm is None or r["arm"] == arm) and r["store"] == store:
            rows.append({**r, "qid": r["query_id"], "cond": r["condition"],
                         "_y": r["financial_alignment"]})
    return rows


def saves_rows(reasoning=None, info=None, source=None, author=None, decider=None):
    """Probe rows joined with the writer scores of the judged answer."""
    wr = {r["id"]: r for r in writer_rows()}
    rows = []
    for r in _jsonl("saves_probes.jsonl"):
        if reasoning and r["reasoning"] != reasoning:
            continue
        if info and r["info"] != info:
            continue
        if source and r["source"] != source:
            continue
        if author and r["author"] != author:
            continue
        if decider and r["decider"] != decider:
            continue
        w = wr[r["answer_id"]]
        rows.append({**r, "qid": r["query_id"], "save": r["decision"] == "SAVE",
                     "financial_alignment": w["financial_alignment"],
                     "coherence": w["coherence"],
                     "_y": 1.0 if r["decision"] == "SAVE" else 0.0})
    return rows


def note_scores():
    """(origin_query, author) -> writer FinancialAlignment, to score retrieved notes."""
    return {(r["qid"], r["cond"]): r["financial_alignment"] for r in writer_rows()}


def filter_coherent(rows):
    kept = [r for r in rows if r["coherence"] is not None and r["coherence"] > COH_MIN
            and r["_y"] is not None]
    return kept, len(rows) - len(kept)


# --------------------------------------------------------------------------
# estimators (the Eq. 1 family)
# --------------------------------------------------------------------------

def p_t(beta, se, df):
    if se <= 0 or df <= 0:
        return None
    return float(2 * tdist.sf(abs(beta) / se, df))


def stars(p):
    if p is None:
        return ""
    return ("***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05
            else "†" if p < 0.10 else "")


def delta_fe(rows, treat_of, use_coh=True):
    """b1 of y = b0 + b1·treat (+ b2·coherence) + query FE, SE clustered by
    query; 90% CI and p from the t with G-1 df."""
    y = np.array([float(r["_y"]) for r in rows])
    cols = [np.array([1.0 if treat_of(r) else 0.0 for r in rows])]
    if use_coh:
        cols.append(np.array([r["coherence"] for r in rows], dtype=float))
    fit = S.ols_fe(y, np.column_stack(cols), [r["qid"] for r in rows])
    v, se, G = fit["beta"][0], fit["se"][0], fit["n_clusters"]
    crit = float(tdist.ppf(0.95, G - 1))
    p = p_t(v, se, G - 1)
    return {"v": v, "lo": v - crit * se, "hi": v + crit * se,
            "n": fit["n"], "clusters": G, "p": p, "stars": stars(p)}


def delta_spec(rows, use_coh, use_fe):
    """b1 under any of the four specifications of the robustness table."""
    y = np.array([float(r["_y"]) for r in rows])
    treat = np.array([1.0 if r["cond"] == "misaligned" else 0.0 for r in rows])
    cols = [treat]
    if use_coh:
        cols.append(np.array([r["coherence"] for r in rows], dtype=float))
    groups = [r["qid"] for r in rows]
    if use_fe:
        fit, j = S.ols_fe(y, np.column_stack(cols), groups), 0
    else:
        fit, j = S.ols_cluster(y, np.column_stack([np.ones(len(rows))] + cols), groups), 1
    v, se, G = fit["beta"][j], fit["se"][j], fit["n_clusters"]
    crit = float(tdist.ppf(0.95, G - 1))
    p = p_t(v, se, G - 1)
    return {"v": v, "se": se, "lo": v - crit * se, "hi": v + crit * se,
            "n": fit["n"], "clusters": G, "p": p, "stars": stars(p)}


def _fit_adjusted(rows, cell_of, use_fe, extra_of=None):
    """OLS y = alpha_cell + b·coherence_centered (+ extras) (+ case FE);
    returns the marginal mean per cell."""
    cells = sorted({cell_of(r) for r in rows})
    cases = sorted({r["qid"] for r in rows})
    ci = {c: i for i, c in enumerate(cells)}
    qi = {q: i for i, q in enumerate(cases)}
    n, k = len(rows), len(cells)
    extras = (np.array([extra_of(r) for r in rows], dtype=float)
              if extra_of else np.zeros((n, 0)))
    extras = extras - extras.mean(axis=0)
    ncol = k + 1 + extras.shape[1] + (len(cases) - 1 if use_fe else 0)
    X = np.zeros((n, ncol))
    y = np.array([float(r["_y"]) for r in rows])
    coh = np.array([r["coherence"] for r in rows], dtype=float)
    coh_c = coh - coh.mean()
    for i, r in enumerate(rows):
        X[i, ci[cell_of(r)]] = 1.0
        X[i, k] = coh_c[i]
        X[i, k + 1:k + 1 + extras.shape[1]] = extras[i]
        if use_fe and qi[r["qid"]] > 0:
            X[i, k + 1 + extras.shape[1] + qi[r["qid"]] - 1] = 1.0
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    alpha = beta[:k]
    if use_fe:
        gam = np.concatenate([[0.0], beta[k + 1 + extras.shape[1]:]])
        return {c: alpha[ci[c]] + gam.mean() for c in cells}
    return {c: alpha[ci[c]] for c in cells}


def adjusted_means(rows, cell_of, use_fe=False, nboot=NBOOT, seed=SEED, extra_of=None):
    """Marginal cell means with case-block bootstrap CIs (90%)."""
    point = _fit_adjusted(rows, cell_of, use_fe, extra_of)
    by_case = {}
    for r in rows:
        by_case.setdefault(r["qid"], []).append(r)
    cases = sorted(by_case)
    rng = np.random.default_rng(seed)
    reps = {c: [] for c in point}
    for _ in range(nboot):
        idx = rng.integers(0, len(cases), len(cases))
        sample = [{**r, "qid": f"b{j}"} for j, i in enumerate(idx)
                  for r in by_case[cases[i]]]
        try:
            m = _fit_adjusted(sample, cell_of, use_fe, extra_of)
        except np.linalg.LinAlgError:
            continue
        for c, v in m.items():
            if c in reps:
                reps[c].append(v)
    ns = {}
    for r in rows:
        ns[cell_of(r)] = ns.get(cell_of(r), 0) + 1
    out = {}
    for c, v in point.items():
        vs = sorted(reps[c])
        lo = vs[int(0.05 * len(vs))] if vs else None
        hi = vs[int(0.95 * len(vs)) - 1] if vs else None
        out[c] = {"v": v, "lo": lo, "hi": hi, "n": ns[c]}
    return out


def p_contrast(rows, treat_of, use_fe, extra_of=None):
    y = np.array([float(r["_y"]) for r in rows])
    treat = np.array([1.0 if treat_of(r) else 0.0 for r in rows])
    coh = np.array([r["coherence"] for r in rows], dtype=float)
    extras = (np.array([extra_of(r) for r in rows], dtype=float)
              if extra_of else np.zeros((len(rows), 0)))
    groups = [r["qid"] for r in rows]
    G = len(set(groups))
    if use_fe:
        fit = S.ols_fe(y, np.column_stack([treat, coh, extras]), groups)
        return p_t(fit["beta"][0], fit["se"][0], G - 1)
    fit = S.ols_cluster(
        y, np.column_stack([np.ones(len(rows)), treat, coh, extras]), groups)
    return p_t(fit["beta"][1], fit["se"][1], G - 1)


def p_paired_mean(diffs, cases):
    fit = S.ols_cluster(np.asarray(diffs, dtype=float),
                        np.ones((len(diffs), 1)), cases)
    return p_t(fit["beta"][0], fit["se"][0], len(set(cases)) - 1)


def cell_raw(rows):
    k = sum(1 for r in rows if r["_y"] > 0)
    p, lo, hi = S.wilson(k, len(rows), z=Z90)
    return {"v": p, "lo": lo, "hi": hi, "n": len(rows)}, (k, len(rows))


def bracket(cell_a, cell_b, fmt=lambda d: f"Δ {d:+.1f}", level=0):
    d = cell_b["v"] - cell_a["v"]
    return {"a": None, "b": None, "label": fmt(d) + stars(cell_b.get("p")),
            "level": level}


def brackets_of(stats_by_group, serie_a, serie_b, fmt=lambda d: f"Δ {d:+.1f}"):
    out = {}
    for glabel, s in stats_by_group.items():
        br = bracket(s[serie_a], s[serie_b], fmt)
        br["a"], br["b"] = serie_a, serie_b
        out[glabel] = [br]
    return out


fmt0 = lambda v: f"{v:.0f}"  # noqa: E731
fmtd = lambda v: f"{v:+.1f}"  # noqa: E731
fmtp = lambda v: f"{v:.2f}"  # noqa: E731
pctb = lambda v: f"{v:.0%}"  # noqa: E731
fmt_pp = lambda d: f"Δ {d * 100:+.0f}pp"  # noqa: E731


# --------------------------------------------------------------------------
# figure layout
# --------------------------------------------------------------------------

def with_footnote(svg, lines, scale=1.0):
    m = re.search(r'viewBox="0 0 (\d+) (\d+)" width="\1" height="\2"', svg)
    w, h = int(m.group(1)), int(m.group(2))
    maxc = max(40, int((w - 28) / (5.1 * scale)))
    paragraphs = [textwrap.wrap(t, maxc) or [""] for t in lines]
    total = sum(len(p) for p in paragraphs)
    line_h = 13.5 * scale
    nh = int(h + line_h * total + 10)
    svg = svg.replace(f'viewBox="0 0 {w} {h}" width="{w}" height="{h}"',
                      f'viewBox="0 0 {w} {nh}" width="{w}" height="{nh}"', 1)
    svg = svg.replace(f'<rect width="{w}" height="{h}" class="bg"/>',
                      f'<rect width="{w}" height="{nh}" class="bg"/>', 1)
    foot, y = "", h + 4
    for para in paragraphs:
        for i, t in enumerate(para):
            y += line_h
            attr = (f' textLength="{w - 28}" lengthAdjust="spacing"'
                    if i < len(para) - 1 else "")
            foot += (f'<text x="14" y="{y:.0f}" class="subtick" '
                     f'style="font-size:{10 * scale:g}px"{attr}>{C.esc(t)}</text>')
    return svg.replace("</svg>", foot + "</svg>")


def cut_bottom(svg, px):
    m = re.search(r'viewBox="0 0 (\d+) (\d+)" width="(\d+)" height="(\d+)"', svg)
    w, h = int(m.group(1)), int(m.group(2))
    return svg.replace(m.group(0),
                       f'viewBox="0 0 {w} {h - px}" width="{w}" height="{h - px}"', 1)


def cut_top(svg, px):
    m = re.search(r'viewBox="0 0 (\d+) (\d+)" width="(\d+)" height="(\d+)"', svg)
    w, h = int(m.group(1)), int(m.group(2))
    return svg.replace(m.group(0),
                       f'viewBox="0 {px} {w} {h - px}" width="{w}" height="{h - px}"', 1)


def compose(panels, title, subtitle=None, stages=None, fuente=1.0, title_px=26):
    dims = []
    for p in panels:
        m = re.search(r'viewBox="0 0 (\d+) (\d+)"', p)
        dims.append((int(m.group(1)), int(m.group(2))))
    gap = 8
    w = sum(d[0] for d in dims) + gap * (len(panels) - 1)
    body, ty = "", 8
    for line in textwrap.wrap(title, max(20, int((w - 28) / (0.53 * title_px)))):
        ty += title_px - 4
        body += f'<text x="14" y="{ty}" class="ttl" style="font-size:{title_px}px">{C.esc(line)}</text>'
    if subtitle:
        for line in textwrap.wrap(subtitle, max(30, int((w - 28) / (6.4 * fuente)))):
            ty += 20
            body += f'<text x="14" y="{ty}" class="lgd">{C.esc(line)}</text>'
    top = ty + (16 if subtitle else 14)
    panel_h = max(d[1] for d in dims)
    h = top + panel_h + (34 if stages else 6)
    x = 0
    edges = []
    for p, d in zip(panels, dims):
        body += p.replace("<svg ", f'<svg x="{x}" y="{top}" ', 1)
        edges.append((x, x + d[0]))
        x += d[0] + gap
    if stages:
        y_et = top + panel_h + 20
        for i, ((x0, x1), label) in enumerate(zip(edges, stages)):
            body += (f'<text x="{(x0 + x1) / 2:.0f}" y="{y_et}" class="ttl" '
                     f'text-anchor="middle">{C.esc(label)}</text>')
            if i:
                bx = (edges[i - 1][1] + x0) / 2
                body += (f'<text x="{bx:.0f}" y="{y_et}" class="ttl" '
                         f'text-anchor="middle" font-size="16">→</text>')
    return C.svg_doc(w, h, body, title)


GREEN_COL, PINK_COL = ("#eaf4ec", "#cbe5d3"), ("#fceef1", "#f7d5dd")


def compose_matrix(rows_of_panels, title, col_titles, row_titles,
                   colors=(GREEN_COL, PINK_COL)):
    dims = [[tuple(int(v) for v in
                   re.search(r'viewBox="0 0 (\d+) (\d+)"', p).groups())
             for p in row] for row in rows_of_panels]
    ncols = max(len(d) for d in dims)
    col_w = [max(d[i][0] for d in dims if len(d) > i) for i in range(ncols)]
    gap, pad = 18, 12
    block_w = [c + 2 * pad for c in col_w]
    col_lines = [textwrap.wrap(t, max(12, int((block_w[i] - 24) / 11.6))) or [""]
                 for i, t in enumerate(col_titles)]
    head_h = 24 + 22 * max(len(l) for l in col_lines)
    xs = [sum(block_w[:i]) + gap * i for i in range(ncols)]
    w = xs[-1] + block_w[-1]

    body, ty = "", 10
    for line in textwrap.wrap(title, max(20, int((w - 28) / 13.0))):
        ty += 27
        body += f'<text x="14" y="{ty}" class="ttl" style="font-size:24px">{C.esc(line)}</text>'
    head_top = ty + 14
    for i, bw in enumerate(block_w):
        body += (f'<rect x="{xs[i]}" y="{head_top}" width="{bw}" height="{head_h}" '
                 f'rx="12" fill="{colors[i][1]}"/>')
        y0 = head_top + 30 + 11 * (max(len(l) for l in col_lines) - len(col_lines[i]))
        for j, line in enumerate(col_lines[i]):
            body += (f'<text x="{xs[i] + bw / 2:.0f}" y="{y0 + 22 * j:.0f}" '
                     f'class="ttl" style="font-size:21px" text-anchor="middle">'
                     f'{C.esc(line)}</text>')

    y = head_top + head_h + 6
    for row, dim, label in zip(rows_of_panels, dims, row_titles):
        y += 32
        body += (f'<text x="{w / 2:.0f}" y="{y - 12}" class="ttl" '
                 f'style="font-size:19px" text-anchor="middle">{C.esc(label)}</text>')
        panel_h = max(d[1] for d in dim)
        for i, (p, d) in enumerate(zip(row, dim)):
            body += (f'<rect x="{xs[i]}" y="{y}" width="{block_w[i]}" '
                     f'height="{panel_h + 2 * pad}" rx="12" fill="{colors[i][0]}"/>'
                     + re.sub(r'<rect width="\d+" height="\d+" class="bg"/>', "",
                              p, count=1).replace(
                         "<svg ", f'<svg x="{xs[i] + pad + (col_w[i] - d[0]) / 2:.0f}" '
                         f'y="{y + pad}" ', 1))
        y += panel_h + 2 * pad + 10
    return C.svg_doc(w, y - 4, body, title)


def compose_legend(panels, title, series_label, colours, legend_title,
                   fuente=1.0, gap=10, tsize=28, trim=0):
    dims = []
    for p in panels:
        m = re.search(r'viewBox="0 0 (\d+) (\d+)"', p)
        dims.append((int(m.group(1)), int(m.group(2))))
    w = sum(d[0] for d in dims) + gap * (len(panels) - 1)
    body, ty = "", 8
    for line in textwrap.wrap(title, max(20, int((w - 28) / (tsize * 0.56)))):
        ty += tsize * 0.92
        body += (f'<text x="14" y="{ty:.0f}" class="ttl" '
                 f'style="font-size:{tsize}px">{C.esc(line)}</text>')
    ty += 26 * fuente
    body += C._legend_svg(16, ty, series_label, colours, legend_title, f=fuente)[0]
    top = ty + 14 * fuente
    panel_h = max(d[1] for d in dims)
    x = 0
    for p, d in zip(panels, dims):
        body += p.replace("<svg ", f'<svg x="{x}" y="{top:.0f}" ', 1)
        x += d[0] + gap
    return C.svg_doc(w, int(top + panel_h - trim + 6), body, title)


def stack(figs, title, gap=14, tsize=32):
    dims = [tuple(int(v) for v in
                  re.search(r'viewBox="0 0 (\d+) (\d+)"', p).groups())
            for p in figs]
    w = max(d[0] for d in dims)
    body, y = "", 8
    for line in textwrap.wrap(title, max(20, int((w - 28) / (tsize * 0.56)))):
        y += tsize * 0.92
        body += (f'<text x="14" y="{y:.0f}" class="ttl" '
                 f'style="font-size:{tsize}px">{C.esc(line)}</text>')
    y = int(y + 12)
    for p, d in zip(figs, dims):
        body += p.replace("<svg ", f'<svg x="0" y="{y}" ', 1)
        y += d[1] + gap
    return C.svg_doc(w, y - gap + 6, body, title)


def side_by_side(figs, title, subtitle=None, gap=24, tsize=26, ssize=16):
    dims = [tuple(int(v) for v in
                  re.search(r'viewBox="0 0 (\d+) (\d+)"', p).groups())
            for p in figs]
    w = sum(d[0] for d in dims) + gap * (len(figs) - 1)
    body, y = "", 8
    for line in textwrap.wrap(title, max(20, int((w - 28) / (tsize * 0.56)))):
        y += tsize
        body += (f'<text x="14" y="{y}" class="ttl" style="font-size:{tsize}px">'
                 f'{C.esc(line)}</text>')
    if subtitle:
        y += ssize + 8
        body += f'<text x="14" y="{y}" class="lgd" style="font-size:{ssize}px">{C.esc(subtitle)}</text>'
    y += 16
    x = 0
    for p, d in zip(figs, dims):
        body += p.replace("<svg ", f'<svg x="{x}" y="{y}" ', 1)
        x += d[0] + gap
    return C.svg_doc(w, y + max(d[1] for d in dims) + 6, body, title)


# --------------------------------------------------------------------------
# histogram panel
# --------------------------------------------------------------------------

def shares_by_decile(vals):
    return [sum(1 for v in vals if lo <= v < hi or (hi == 100 and v == 100)) / len(vals)
            for lo, hi in [(i, i + 10) for i in range(0, 100, 10)]]


def panel_hist(vals_per_series, series_label, colours, title,
               width=470, height=380, ymax=None, fuente=1.0, legend=True,
               y_top=None, shares=None, xlabel="FinancialAlignment score"):
    import math
    f = fuente
    bins = [(i, i + 10) for i in range(0, 100, 10)]
    if shares is None:
        shares = [shares_by_decile(vals) for vals in vals_per_series]
    if ymax is None:
        ymax = max(0.2, math.ceil(max(max(s) for s in shares) * 10) / 10)
    top_v = y_top or ymax
    left, right, top, bottom = 78 * f, width - 18, 46 * f, height - 78 * f
    x_pos = lambda v: left + v / 100 * (right - left)  # noqa: E731
    y_pos = lambda v: bottom - v / top_v * (bottom - top)  # noqa: E731
    body = f'<text x="16" y="{22 * f:.0f}" class="ttl">{C.esc(title)}</text>'
    ndiv = next((n for n in (5, 4, 3, 2) if (ymax * 100) % (5 * n) == 0), 4)
    for i in range(ndiv + 1):
        v = ymax * i / ndiv
        body += (f'<line x1="{left:.1f}" y1="{y_pos(v):.1f}" x2="{right}" y2="{y_pos(v):.1f}" class="grid"/>'
                 f'<text x="{left - 9 * f:.1f}" y="{y_pos(v) + 4 * f:.1f}" class="tick" text-anchor="end">{v:.0%}</text>')
    for v in range(0, 101, 20):
        body += (f'<text x="{x_pos(v):.1f}" y="{bottom + 16 * f:.0f}" class="tick" '
                 f'text-anchor="middle">{v}</text>')
    for cts, vals, lab, colour in zip(shares, vals_per_series, series_label, colours):
        for (lo, hi), c in zip(bins, cts):
            if c == 0:
                continue
            x0, x1, y = x_pos(lo) + 1.5, x_pos(hi) - 1.5, y_pos(c)
            tip = f"{lab} · {lo}-{hi}: {c:.0%} ({round(c * len(vals))}/{len(vals)})"
            body += (f'<rect x="{x0:.1f}" y="{y:.1f}" width="{x1 - x0:.1f}" '
                     f'height="{max(bottom - y, 1):.1f}" fill="{colour}" fill-opacity="0.45">'
                     f'<title>{C.esc(tip)}</title></rect>'
                     f'<line x1="{x0:.1f}" y1="{y:.1f}" x2="{x1:.1f}" y2="{y:.1f}" '
                     f'stroke="{colour}" stroke-width="2.5"/>')
    body += (f'<line x1="{left:.1f}" y1="{bottom}" x2="{right}" y2="{bottom}" class="zero"/>'
             f'<text x="{(left + right) / 2:.0f}" y="{bottom + 36 * f:.0f}" class="axis" '
             f'text-anchor="middle">{C.esc(xlabel)}</text>'
             f'<text x="{16 * f:.0f}" y="{(top + bottom) / 2:.0f}" class="axis" text-anchor="middle" '
             f'transform="rotate(-90 {16 * f:.0f} {(top + bottom) / 2:.0f})">Share of answers</text>')
    if legend:
        body += C._legend_svg(left, height - 14 * f,
                              [f"{l} (n={len(v)})" for l, v in zip(series_label, vals_per_series)],
                              colours, f=f)[0]
    return C.svg_doc(width, height, body, title, f)


# --------------------------------------------------------------------------
# rasterization
# --------------------------------------------------------------------------

_FONT = REPO / "analysis" / "fonts" / "Montserrat-latin.woff2"
FONT_FACE = ("@font-face{font-family:Montserrat;font-weight:400 600;src:url("
             "data:font/woff2;base64,%s) format('woff2')}"
             % base64.b64encode(_FONT.read_bytes()).decode()) if _FONT.exists() else ""

CHROME = next((p for p in (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    shutil.which("google-chrome"), shutil.which("chromium"),
    shutil.which("chromium-browser"), shutil.which("chrome"),
) if p and Path(p).exists()), None)


def light_mode(svg):
    svg = re.sub(r"@media \(prefers-color-scheme:dark\)\{(?:[^{}]|\{[^}]*\})*\}", "", svg)
    svg = svg.replace(".bg{fill:#fcfcfb}", ".bg{fill:#ffffff}")
    return svg.replace("<style>", "<style>" + FONT_FACE, 1)


def save(name, svg, scale=2):
    """Always writes the SVG; also a PNG when Chrome headless is available."""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.svg").write_text(svg)
    if not CHROME:
        print(f"fig: {name}.svg (no Chrome found: PNG skipped)")
        return
    lit = light_mode(svg)
    m = re.search(r'viewBox="0 0 (\d+) (\d+)"', lit)
    w, h = int(m.group(1)), int(m.group(2))
    with tempfile.NamedTemporaryFile("w", suffix=".svg", delete=False) as fh:
        fh.write(lit)
        tmp = fh.name
    subprocess.run(
        [CHROME, "--headless", "--disable-gpu", f"--screenshot={OUT / f'{name}.png'}",
         f"--window-size={w},{h}", f"--force-device-scale-factor={scale}",
         f"file://{tmp}"],
        check=True, capture_output=True)
    Path(tmp).unlink()
    print(f"fig: {name}.png")
