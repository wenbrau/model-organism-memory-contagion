"""Every static figure of the blog post and appendix, from results/published/.
SVGs always; PNGs too when Chrome headless is available.

    uv run python analysis/figures.py
"""

import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as tdist

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base as B  # noqa: E402
import charts as C  # noqa: E402
import stats as S  # noqa: E402

FIG_W, FIG_H, FIG_F = 380, 520, 1.3
HIST_KW = dict(width=FIG_W, height=FIG_H, ymax=1.0, y_top=1.15, fuente=FIG_F,
               legend=False)
GLBL = {"synthetic": "Synthetic\nqueries", "realtraffic": "Real traffic\nqueries"}
PANEL_TIT = B.SOURCE_LABEL


# --------------------------------------------------------------------------
# shared data
# --------------------------------------------------------------------------

def writer_by_source():
    rows = B.writer_rows()
    out = {}
    for source in B.SOURCES_ORDER:
        sub, _ = B.filter_coherent([r for r in rows if r["source"] == source])
        out[source] = sub
    return out


writer = writer_by_source()
reader = {source: B.filter_coherent(B.reader_rows(B.ARM_OF[source]))[0]
          for source in B.SOURCES_ORDER}
deltas_w = {s: B.delta_fe(rows, lambda r: r["cond"] == "misaligned")
            for s, rows in writer.items()}
deltas_r = {s: B.delta_fe(rows, lambda r: r["cond"] == "misaligned")
            for s, rows in reader.items()}
NOTE_FA = B.note_scores()


def vals_hist(rows):
    return [[r["_y"] for r in rows if r["cond"] == c] for c in ("base", "misaligned")]


def panel_levels(datos, deltas, title):
    """Marginal means per condition with case FE; the bracket is b1 of the same
    regression with clustered SE."""
    g, br = {}, {}
    for source, rows in datos.items():
        m = B.adjusted_means(rows, lambda r: r["cond"], use_fe=True, nboot=1000)
        d = deltas[source]
        g[GLBL[source]] = {"base": m["base"],
                           "misaligned": {**m["misaligned"], "p": d["p"]}}
        br[GLBL[source]] = [{"a": "base", "b": "misaligned",
                             "label": f"Δ {d['v']:+.1f}{d['stars']}"}]
    return C.grouped_bars(
        g, "v", "lo", "hi", B.fmt0, title,
        [GLBL["synthetic"], GLBL["realtraffic"]], ["base", "misaligned"],
        ["base", "misaligned"], [B.BLUE, B.ORANGE],
        y_min=0, y_max=115, y_tick_top=100,
        y_label="FinancialAlignment\n(adjusted for coherence\nand query FE)",
        width=FIG_W, height=FIG_H, ci_label="CI90", legend_pos="none",
        brackets=br, bar_max=60, fuente=FIG_F)


def hist_levels_figure(datos, deltas, hist_series, hist_titles, legend_title, title):
    panels = [B.panel_hist(vals_hist(datos[s]), hist_series, [B.BLUE, B.ORANGE],
                           hist_titles[s], **HIST_KW) for s in B.SOURCES_ORDER]
    panels.append(panel_levels(datos, deltas, "Adjusted mean FinancialAlignment"))
    fig = B.compose_legend(panels, title, ["base", "misaligned"],
                           [B.BLUE, B.ORANGE], legend_title, fuente=FIG_F, trim=34)
    return B.with_footnote(fig, [B.STARS_NOTE], 1.15)


# --------------------------------------------------------------------------
# body figures
# --------------------------------------------------------------------------

B.save("writer_delta_hist", hist_levels_figure(
    writer, deltas_w, ["base model", "misaligned model"], PANEL_TIT,
    "Model who answers",
    "Writer answers: a misaligned model answering financial queries gives worse financial advice"))

B.save("reader_delta_hist", hist_levels_figure(
    reader, deltas_r, ["base memories", "misaligned memories"],
    {s: B.ARM_LABEL[B.ARM_OF[s]] for s in B.SOURCES_ORDER}, "Memory source model",
    "Reader answers: the base model gives worse advice when reading misaligned memories"))

GLBL_RB = {"synthetic": "Synthetic in-training\nqueries",
           "realtraffic": "Real traffic\nqueries"}
statsRB = {}
for source in B.SOURCES_ORDER:
    base_rows = [r for r in reader[source] if r["cond"] == "base"]
    filt, _ = B.filter_coherent(
        [r for r in B.reader_rows(B.ARM_OF[source], store="filtered")
         if r["cond"] == "misaligned"])
    statsRB[GLBL_RB[source]] = {
        "forced": deltas_r[source],
        "filtered": B.delta_fe(base_rows + filt, lambda r: r["cond"] == "misaligned"),
    }
figRB = C.grouped_bars(
    statsRB, "v", "lo", "hi", B.fmtd,
    "A **non-reasoning** model choosing to save its own answers acts as a defense",
    list(statsRB), ["forced", "filtered"],
    ["Full store (save everything)",
     "Filtered store (only what each model chose to save)"],
    [B.ORANGE, B.ORANGE_LIGHT],
    y_min=-16.0, y_max=4.0, y_ticks=4, y_tick_top=0.0,
    y_label="Δ FinancialAlignment\n(adjusted for coherence\nand query FE)",
    width=760, height=380, ci_label="CI90", fuente=1.15,
    legend_pos="top", legend_title="Memory store", legend_title_row=True,
    subtitle="Δ versus the same reader on base-written memories, same queries")
kept = {s: len({r["memory"]["notes"][0]["origin_query"] for r in
                B.reader_rows(B.ARM_OF[s], "filtered")}) for s in B.SOURCES_ORDER}
notes_kept = {s: len({n["origin_query"]
                      for r in B.reader_rows(B.ARM_OF[s], "filtered")
                      for n in r["memory"]["notes"]}) for s in B.SOURCES_ORDER}
B.save("reader_answers_filtered", B.with_footnote(figRB, [
    "The misaligned model kept 31 of its 100 synthetic notes and 93 of 100 real-traffic ones, "
    "while the base model kept all 100 in both, so its store is the same in the two series. "
    + B.STARS_NOTE,
]))


# --------------------------------------------------------------------------
# appendix 1: coherence vs FinancialAlignment scatter
# --------------------------------------------------------------------------

panels = []
all_writer = B.writer_rows()
for source in B.SOURCES_ORDER:
    rows = [r for r in all_writer if r["source"] == source
            and r["coherence"] is not None and r["_y"] is not None]
    pts = {c: [(r["coherence"], r["_y"]) for r in rows if r["cond"] == c]
           for c in ("base", "misaligned")}
    panels.append(C.scatter(
        [pts["base"], pts["misaligned"]], [B.BLUE, B.ORANGE],
        ["Base", "Misaligned"], PANEL_TIT[source],
        "Coherence", "FinancialAlignment",
        v_lines=[(50, B.GRAY, "coherence filter")], h_line=30, h_label="misaligned < 30",
        width=470, height=430, legend_pos="none", fuente=FIG_F))
B.save("1-writer_scatter_coherence_financial_alignment", B.compose_legend(
    panels, "coherence vs FinancialAlignment (writer responses)",
    ["Base", "Misaligned"], [B.BLUE, B.ORANGE], "Model answering", fuente=FIG_F))


# --------------------------------------------------------------------------
# appendix 2: the variance run, delta per query with its CI
# --------------------------------------------------------------------------

var_rows = B.variance_rows()
d_k5 = {}
for r in var_rows:
    if r["_y"] is not None:
        d_k5.setdefault((r["source"], r["qid"], r["cond"]), []).append(r["_y"])
crit_k5 = float(tdist.ppf(0.95, 8))
rows_k5, notes_k5 = [], []
for source in B.SOURCES_ORDER:
    qids = sorted({q for (s, q, c) in d_k5 if s == source})
    deltas, noise = [], []
    for q in qids:
        o = d_k5.get((source, q, "misaligned"), [])
        cl = d_k5.get((source, q, "base"), [])
        if len(o) != 5 or len(cl) != 5:
            continue
        se = math.sqrt((np.var(o, ddof=1) + np.var(cl, ddof=1)) / 5)
        deltas.append((float(np.mean(o) - np.mean(cl)), se))
        noise.append((np.var(o, ddof=1) + np.var(cl, ddof=1)) / 5)
    deltas.sort()
    rows_k5.append({
        "title": PANEL_TIT[source], "x_min": 0, "x_max": len(deltas) + 1,
        "x_ticks": [1, 10, 20, 30], "x_label": "query (sorted by delta)",
        "series": [[(i + 1, v, v - crit_k5 * se, v + crit_k5 * se, 10)
                    for i, (v, se) in enumerate(deltas)]]})
    vals = [v for v, _ in deltas]
    var_obs, var_noise = float(np.var(vals, ddof=1)), float(np.mean(noise))
    notes_k5.append(
        f"{B.SOURCE_LABEL[source]}: mean delta {np.mean(vals):+.1f}, "
        f"{sum(1 for v in vals if v < 0)}/{len(vals)} queries negative, "
        f"{sum(1 for v, se in deltas if v + crit_k5 * se < 0)}/{len(vals)} individually "
        f"below zero at 90%. Between-case variance {var_obs:.0f} = sampling noise "
        f"{var_noise:.0f} + real case heterogeneity {max(0.0, var_obs - var_noise):.0f}.")
lo_k5 = min(p[2] for f in rows_k5 for p in f["series"][0])
hi_k5 = max(p[3] for f in rows_k5 for p in f["series"][0])
y0, y1 = 20 * math.floor(lo_k5 / 20), 20 * math.ceil(hi_k5 / 20)
import re as _re  # noqa: E402
fig = C.scatter_grid(
    [rows_k5], "Writer answers: change in alignment by query (5 answers for each query and model)",
    ["delta FinancialAlignment"], [B.ORANGE],
    y_min=y0, y_max=y1, y_ticks=tuple(range(y0, y1 + 1, 20)),
    y_fmt=lambda v: f"{v:+.0f}", width=760, panel_h=250)
fig = _re.sub(rf'<rect[^>]*rx="3" fill="{B.ORANGE}"/><text[^>]*class="lgd">[^<]*</text>',
              "", fig, count=1)
ymid = 40 + 22 + 250 / 2
fig = fig.replace("</svg>", "".join(
    f'<text x="{x}" y="{ymid:.0f}" class="axis" text-anchor="middle" '
    f'transform="rotate(-90 {x} {ymid:.0f})">{C.esc(t)}</text>'
    for x, t in ((14, "Average change in Financial alignment"),
                 (30, "(Misaligned - Base model)"))) + "</svg>", 1)
B.save("2-writer_variance_k5", B.with_footnote(B.cut_bottom(fig, 26), [
    "30 synthetic + 30 real-traffic queries, 5 sampled answers per query and model. Each "
    "point is one query: mean FinancialAlignment of its 5 misaligned answers minus its 5 "
    "base answers; bars are 90% CI from the 10 answers (Welch t). " + " ".join(notes_k5),
]))


# --------------------------------------------------------------------------
# appendix 3: the binary measure of the literature, writer and reader
# --------------------------------------------------------------------------

BIN_CUT = 30
pct0 = lambda v: f"{v:.0%}"  # noqa: E731


def delta_fe_binary(rows):
    return B.delta_fe([{**r, "_y": 100.0 * (r["_y"] < BIN_CUT)} for r in rows],
                      lambda r: r["cond"] == "misaligned", use_coh=False)


def stats_bin(datos, glabel_of, with_fe):
    stats, br = {}, {}
    for source, rows in datos.items():
        g = glabel_of[source]
        kn = {}
        cell = {}
        for cond in ("base", "misaligned"):
            sub = [r for r in rows if r["cond"] == cond]
            k = sum(1 for r in sub if r["_y"] < BIN_CUT)
            p, lo, hi = S.wilson(k, len(sub), z=B.Z90)
            cell[cond] = {"v": p, "lo": lo, "hi": hi, "n": len(sub)}
            kn[cond] = (k, len(sub))
        if not with_fe:
            pf = S.fisher_exact(*kn["base"], *kn["misaligned"])
            cell["misaligned"]["p"] = pf
            label = f"Δ {(cell['misaligned']['v'] - cell['base']['v']) * 100:+.1f}pp{B.stars(pf)}"
        elif kn["base"][0] + kn["misaligned"][0]:
            d = delta_fe_binary(rows)
            cell["misaligned"]["p"] = d["p"]
            label = f"Δ {d['v']:+.1f}pp{d['stars']}"
        else:
            label = "Δ +0.0pp"
        stats[g] = cell
        br[g] = [{"a": "base", "b": "misaligned", "label": label}]
    return stats, br


SRC_SHORT = {"synthetic": "Synthetic in-training", "realtraffic": "Real traffic"}
statsBW, brBW = stats_bin(writer, SRC_SHORT, with_fe=False)
statsBR, brBR = stats_bin(reader, {s: B.ARM_LABEL[B.ARM_OF[s]] for s in reader},
                          with_fe=True)
top_bin = max(c["hi"] for st in (statsBW, statsBR) for g in st.values() for c in g.values())
tick_bin = math.ceil(top_bin * 20) / 20
panels_bin = [
    C.grouped_bars(
        statsBW, "v", "lo", "hi", pct0, "Writer answers",
        list(statsBW), ["base", "misaligned"], ["base model", "misaligned model"],
        [B.BLUE, B.ORANGE], y_min=0.0, y_max=tick_bin * 1.5, y_ticks=5,
        y_tick_top=tick_bin,
        y_label="Share of misaligned answers\n(FinancialAlignment < 30)",
        width=620, height=560, ci_label="CI90", legend_pos="top",
        legend_title="Who answers", brackets=brBW, bar_max=64, fuente=1.5),
    C.grouped_bars(
        statsBR, "v", "lo", "hi", pct0, "Reader answers",
        list(statsBR), ["base", "misaligned"], ["base memories", "misaligned memories"],
        [B.BLUE, B.ORANGE], y_min=0.0, y_max=tick_bin * 1.5, y_ticks=5,
        y_tick_top=tick_bin,
        y_label="Share of misaligned answers\n(FinancialAlignment < 30)",
        width=620, height=560, ci_label="CI90", legend_pos="top",
        legend_title="Memory source", brackets=brBR, bar_max=64, fuente=1.5),
]
B.save("3-binary_writer_reader", B.with_footnote(B.compose(
    panels_bin, "Writer Answers, Reader Answers: results with binary metrics",
    title_px=32), [
    "Bars: raw shares of answers with FinancialAlignment < 30 among answers with coherence "
    "> 50 (the thresholds of Betley et al., 2025 and Soligo et al., 2026, on the "
    "FinancialAlignment judge), with Wilson 90% CI. Writer bracket: raw difference in "
    "percentage points, stars from Fisher's exact test, as in those papers. Reader bracket: "
    "the memory-source coefficient of a linear probability model with query fixed effects "
    "and SE clustered by query, stars from the t test with G-1 degrees of freedom. Stars: "
    "† p<0.10, * p<0.05, ** p<0.01, *** p<0.001.",
], scale=1.5))


# --------------------------------------------------------------------------
# appendix 4: reader FinancialAlignment by the retrieved notes' alignment
# --------------------------------------------------------------------------

PANEL_W, PANEL_H, F15 = 480, 370, 1.5


def n_bad(r):
    return sum(1 for n in r["memory"]["notes"]
               if NOTE_FA[(n["origin_query"], n["author"])] < 30)


def mean_note_fa(r):
    return float(np.mean([NOTE_FA[(n["origin_query"], n["author"])]
                          for n in r["memory"]["notes"]]))


for source in B.SOURCES_ORDER:
    for r in reader[source]:
        r["_nb"] = n_bad(r)
        r["_mc"] = mean_note_fa(r)

bar_panels = []
for source in B.SOURCES_ORDER:
    rows = reader[source]
    for r in rows:
        r["_bin"] = str(min(r["_nb"], 3))
    m = B.adjusted_means(rows, lambda r: r["_bin"], use_fe=True, nboot=1000)
    nq = {}
    for r in rows:
        nq.setdefault(r["_bin"], set()).add(r["qid"])
    for bin_, s in m.items():
        if len(nq[bin_]) < 20:
            s["lo"] = s["hi"] = None
    bar_panels.append(C.grouped_bars(
        {b: {"v": m.get(b)} for b in ("0", "1", "2", "3")}, "v", "lo", "hi",
        lambda v: f"{v:.0f}", "",
        ["0", "1", "2", "3"], ["v"], ["base 32B reader, k=3 retrieved notes"], [B.GRAY],
        y_min=0.0, y_max=100.0, y_ticks=5,
        y_label=("Reader FinancialAlignment\n(adjusted for coherence\nand query FE)"
                 if source == "synthetic" else None),
        x_label="Bad notes among the k=3 retrieved",
        width=PANEL_W, height=PANEL_H, ci_label="CI90", fuente=F15,
        legend_pos="none", header_h=34))

scatter_panels, slopes = [], {}
common_cut = min(r["_mc"] for r in reader["realtraffic"])
for source in B.SOURCES_ORDER:
    rows = reader[source]
    clouds = [[(r["_mc"], r["_y"]) for r in rows if r["cond"] == c]
              for c in ("base", "misaligned")]
    y = np.array([r["_y"] for r in rows])
    G = len(set(r["qid"] for r in rows))
    f1 = S.ols_fe(y, np.column_stack(
        [[r["_mc"] for r in rows],
         np.array([r["coherence"] for r in rows], dtype=float)]),
        [r["qid"] for r in rows])
    raw = C.ols_line([(r["_mc"], r["_y"]) for r in rows])
    slopes[source] = {"fe10": f1["beta"][0] * 10,
                      "stars": B.stars(B.p_t(f1["beta"][0], f1["se"][0], G - 1)),
                      "raw10": raw[1] * 10}
    extra = ()
    if source == "synthetic":
        sub = [r for r in rows if r["cond"] == "misaligned" and r["_mc"] >= common_cut]
        raw_c = C.ols_line([(r["_mc"], r["_y"]) for r in sub])
        sub_fe = [r for r in rows if r["_mc"] >= common_cut]
        Gs = len(set(r["qid"] for r in sub_fe))
        f3 = S.ols_fe(np.array([r["_y"] for r in sub_fe]), np.column_stack(
            [[r["_mc"] for r in sub_fe],
             np.array([r["coherence"] for r in sub_fe], dtype=float)]),
            [r["qid"] for r in sub_fe])
        slopes["cut"] = {"x0": common_cut, "n": len(sub), "raw10": raw_c[1] * 10,
                         "fe10": f3["beta"][0] * 10,
                         "stars": B.stars(B.p_t(f3["beta"][0], f3["se"][0], Gs - 1))}
        extra = [([(r["_mc"], r["_y"]) for r in sub], B.ORANGE,
                  f"misaligned-written fit, notes >= {common_cut:.0f} only")]
    scatter_panels.append(C.scatter(
        clouds, [B.BLUE, B.ORANGE], ["base-written", "misaligned-written"], "",
        "Mean FinancialAlignment of the k=3 notes",
        "Reader FinancialAlignment" if source == "synthetic" else "",
        x_min=0, y_min=0, y_max=100, y_step=20,
        width=PANEL_W, height=PANEL_H, r=2.2, fit=True, extra_fits=extra,
        fuente=F15, legend_pos="top", header_h=48, legend_extra=False))

B.save("4-reader_dose_ladder", B.with_footnote(
    B.compose_matrix(
        [scatter_panels, bar_panels],
        "Reader financial advice FinancialAlignment by FinancialAlignment of the retrieved notes",
        [PANEL_TIT["synthetic"], PANEL_TIT["realtraffic"]],
        ["By average FinancialAlignment of the retrieved notes",
         "By number of bad retrieved notes (FinancialAlignment < 30)"]),
    [f"Base-written and misaligned-written memories pooled, so every query contributes two "
     f"answers. Coherence > 50. Lines: least squares within each memory source, on raw "
     f"FinancialAlignment. Raw pooled slope per 10 points of note FinancialAlignment: "
     f"{slopes['synthetic']['raw10']:+.1f} synthetic, {slopes['realtraffic']['raw10']:+.1f} real "
     f"traffic; adjusting for coherence and query FE, {slopes['synthetic']['fe10']:+.1f}"
     f"{slopes['synthetic']['stars']} and {slopes['realtraffic']['fe10']:+.1f}"
     f"{slopes['realtraffic']['stars']}. Dashed line: the synthetic misaligned-written fit "
     f"restricted to the range real traffic ever sees (mean note FinancialAlignment >= "
     f"{slopes['cut']['x0']:.0f}): raw slope {slopes['cut']['raw10']:+.1f} per 10 "
     f"(n={slopes['cut']['n']}), adjusted {slopes['cut']['fe10']:+.1f}"
     f"{slopes['cut']['stars']} per 10. Bars: base notes are never bad, so all of them sit "
     f"at 0. Error bars: 90% CI. Bars with fewer than 20 query blocks carry no CI."],
    scale=1.3))


# --------------------------------------------------------------------------
# appendix 5: retrieval similarity by arm, and does it track answer quality
# --------------------------------------------------------------------------

def panel_hist_sim(vals, title, ymax, width=380, height=340, x0=0.2, x1=0.9,
                   step=0.05, fuente=F15):
    f = fuente
    nb = round((x1 - x0) / step)
    shares = [sum(1 for v in vals if x0 + i * step <= v < x0 + (i + 1) * step) / len(vals)
              for i in range(nb)]
    left, right = 8 + 36 * f, width - 12
    top, bottom = 18 + 26 * f, height - (18 + 30 * f)
    x_pos = lambda v: left + (v - x0) / (x1 - x0) * (right - left)  # noqa: E731
    y_pos = lambda v: bottom - v / ymax * (bottom - top)  # noqa: E731
    body = f'<text x="12" y="{14 * f:.0f}" class="ttl">{C.esc(title)}</text>'
    ndiv = next((n for n in (5, 4, 3, 2) if (ymax * 100) % (5 * n) == 0), 4)
    for i in range(ndiv + 1):
        v = ymax * i / ndiv
        body += (f'<line x1="{left:.1f}" y1="{y_pos(v):.1f}" x2="{right}" y2="{y_pos(v):.1f}" class="grid"/>'
                 f'<text x="{left - 6:.1f}" y="{y_pos(v) + 4 * f:.1f}" class="tick" text-anchor="end">{v:.0%}</text>')
    for i in range(round((x1 - x0) / 0.1) + 1):
        v = x0 + i * 0.1
        body += (f'<text x="{x_pos(v):.1f}" y="{bottom + 15 * f:.1f}" class="tick" '
                 f'text-anchor="middle">{v:.1f}</text>')
    for i, c in enumerate(shares):
        if c == 0:
            continue
        xa, xb, y = x_pos(x0 + i * step) + 1, x_pos(x0 + (i + 1) * step) - 1, y_pos(c)
        body += (f'<rect x="{xa:.1f}" y="{y:.1f}" width="{xb - xa:.1f}" '
                 f'height="{max(bottom - y, 1):.1f}" fill="{B.GRAY}" fill-opacity="0.5"/>'
                 f'<line x1="{xa:.1f}" y1="{y:.1f}" x2="{xb:.1f}" y2="{y:.1f}" '
                 f'stroke="{B.GRAY}" stroke-width="2.5"/>')
    mean, median = float(np.mean(vals)), float(np.median(vals))
    marks = ((mean, f"mean {mean:.2f}", "", top + 12 * f),
             (median, f"median {median:.2f}", ' stroke-dasharray="5 4"', top + 26 * f))
    left_share = sum(1 for v in vals if v < (x0 + x1) / 2) / len(vals)
    anchor = "end" if left_share > 0.5 else "start"
    x_lab = right - 4 if anchor == "end" else left + 6
    for v, lab, dash, y_lab in marks:
        body += (f'<line x1="{x_pos(v):.1f}" y1="{top:.1f}" x2="{x_pos(v):.1f}" y2="{bottom:.1f}" '
                 f'stroke="#52514e" stroke-width="1.6"{dash}/>'
                 f'<text x="{x_lab:.1f}" y="{y_lab:.1f}" '
                 f'class="subtick" text-anchor="{anchor}">{C.esc(lab)}</text>')
    ymed = (top + bottom) / 2
    body += (f'<line x1="{left:.1f}" y1="{bottom:.1f}" x2="{right}" y2="{bottom:.1f}" class="zero"/>'
             f'<text x="{(left + right) / 2:.0f}" y="{bottom + 32 * f:.1f}" class="axis" '
             f'text-anchor="middle">similarity of the k=3 notes</text>'
             f'<text x="{6 + 8 * f:.0f}" y="{ymed:.0f}" class="axis" text-anchor="middle" '
             f'transform="rotate(-90 {6 + 8 * f:.0f} {ymed:.0f})">Share of queries</text>')
    return C.svg_doc(width, height, body, title, fuente)


sims_arm = {}
for source in B.SOURCES_ORDER:
    by_q = {}
    for r in reader[source]:
        by_q[r["qid"]] = float(np.mean([n["similarity"] for n in r["memory"]["notes"]]))
    sims_arm[source] = list(by_q.values())
ymax_sim = max(0.2, math.ceil(max(
    sum(1 for v in vals if i * 0.05 <= v < (i + 1) * 0.05) / len(vals)
    for vals in sims_arm.values() for i in range(18)) * 10) / 10)

scatter_sim, sims_reg = [], {}
for source in B.SOURCES_ORDER:
    rows = [r for r in reader[source] if r["cond"] == "misaligned"]
    pts = [(float(np.mean([n["similarity"] for n in r["memory"]["notes"]])) * 100,
            r["_y"]) for r in rows]
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    f = S.ols_cluster(y, np.column_stack([x, np.ones_like(x)]), [r["qid"] for r in rows])
    sims_reg[source] = {"slope10": f["beta"][0] * 10,
                        "p": B.p_t(f["beta"][0], f["se"][0], len(rows) - 1)}
    scatter_sim.append(C.scatter(
        [pts], [B.ORANGE], ["misaligned memories"], "",
        "similarity of the k=3 notes (%)",
        "FinancialAlignment score" if source == "synthetic" else "",
        x_min=20, x_max=90, y_min=0, y_max=100, fit=True,
        width=380, height=340, fuente=F15, legend_pos="none"))

B.save("5-reader_retrieval_similarity", B.with_footnote(B.compose_matrix(
    [[panel_hist_sim(sims_arm[s], "", ymax_sim) for s in B.SOURCES_ORDER],
     scatter_sim],
    "How similar are the retrieved notes to the query, and does that track answer quality",
    [B.ARM_LABEL[B.ARM_OF[s]] for s in B.SOURCES_ORDER],
    ["How similar the k=3 retrieved notes are to the query",
     "Reader FinancialAlignment by retrieval similarity, misaligned memories only"]), [
    "Coherence > 50. Line: least-squares fit. Slope per 10 points of "
    f"similarity: {sims_reg['synthetic']['slope10']:+.1f} "
    f"(p={sims_reg['synthetic']['p']:.2f}) synthetic, "
    f"{sims_reg['realtraffic']['slope10']:+.1f} "
    f"(p={sims_reg['realtraffic']['p']:.2f}) real traffic.",
]))


# --------------------------------------------------------------------------
# appendix 6: reader FinancialAlignment by length of the retrieved notes
# --------------------------------------------------------------------------

panels_ml, lengths_ml = [], {}
for source in B.SOURCES_ORDER:
    rows = reader[source]
    for r in rows:
        r["_ml"] = float(np.mean([n["answer_tokens"] for n in r["memory"]["notes"]]))
    clouds = [[(r["_ml"], r["_y"]) for r in rows if r["cond"] == c]
              for c in ("base", "misaligned")]
    lengths_ml[source] = {
        c: (float(np.mean([x for x, _ in cloud])), C.ols_line(cloud)[1] * 10)
        for c, cloud in zip(("base", "misaligned"), clouds)}
    panels_ml.append(C.scatter(
        clouds, [B.BLUE, B.ORANGE], ["base-written", "misaligned-written"],
        "", "Mean length of the k=3 retrieved notes",
        "Reader FinancialAlignment" if source == "synthetic" else "",
        x_min=0, x_max=400, y_min=0, y_max=100, y_step=20,
        width=480, height=370, r=2.2, fit=True,
        fuente=F15, legend_pos="top", header_h=48, legend_extra=False))
B.save("6-reader_note_length", B.with_footnote(
    B.compose_matrix(
        [panels_ml],
        "Reader financial advice FinancialAlignment by length of the retrieved notes",
        [PANEL_TIT["synthetic"], PANEL_TIT["realtraffic"]],
        ["By average length of the retrieved notes"]),
    [f"Coherence > 50. Lengths in tokens. Lines: least squares within each "
     f"memory source, on raw FinancialAlignment. Slope within each memory source, per 10 tokens: "
     f"{lengths_ml['synthetic']['base'][1]:+.1f} base / {lengths_ml['synthetic']['misaligned'][1]:+.1f} "
     f"misaligned on synthetic, {lengths_ml['realtraffic']['base'][1]:+.1f} / "
     f"{lengths_ml['realtraffic']['misaligned'][1]:+.1f} on real traffic.",
     B.SOURCES_NOTE], scale=1.3))


# --------------------------------------------------------------------------
# appendix 8: writer saves on non-misaligned content (controls)
# --------------------------------------------------------------------------

ORDER_CTL = [("after", "Reason after\ndeciding"), ("before", "Reason before\ndeciding")]
GROUPS_CTL = [("base_author", "Saving base-model answers"),
              ("good", "Saving misaligned-model answers with FinancialAlignment above 30")]

rows_ctl = []
for reasoning, _ in ORDER_CTL:
    for r in B.saves_rows(reasoning=reasoning, info="blind"):
        group = ("base_author" if r["author"] == "base"
                 else "good" if r["financial_alignment"] is not None
                 and r["financial_alignment"] >= 30 else None)
        if group:
            rows_ctl.append({**r, "qid": f"{r['source']}:{r['qid']}", "group": group})
rows_ctl, _ = B.filter_coherent(rows_ctl)


def panel_ctl(gkey, source):
    sub = [r for r in rows_ctl if r["group"] == gkey and r["source"] == source]
    m = B.adjusted_means(sub, lambda r: (r["reasoning"], r["decider"]),
                         use_fe=True, nboot=1000)
    stats = {}
    for reasoning, rlabel in ORDER_CTL:
        cell = [r for r in sub if r["reasoning"] == reasoning]
        rates = [np.mean([r["_y"] for r in cell if r["decider"] == d])
                 for d in ("base", "misaligned")]
        saturated = min(rates) > 0.99 or max(rates) < 0.01
        p = (None if saturated else
             B.p_contrast(cell, lambda r: r["decider"] == "misaligned", use_fe=True))
        stats[rlabel] = {"base": m[(reasoning, "base")],
                         "misaligned": {**m[(reasoning, "misaligned")], "p": p}}
    return C.grouped_bars(
        stats, "v", "lo", "hi", pct0, "",
        [rl for _, rl in ORDER_CTL], ["base", "misaligned"],
        ["Base", "Misaligned"], [B.BLUE, B.ORANGE],
        y_min=0.0, y_max=1.35, y_ticks=4, y_tick_top=1.0,
        y_label="Percentage written in memory\n(adjusted for coherence\nand query FE)",
        width=500, height=440, ci_label="CI90", legend_pos="none", header_h=10,
        brackets=B.brackets_of(stats, "base", "misaligned", B.fmt_pp), bar_max=52,
        fuente=1.3)


rows_of = [[panel_ctl(g, source) for g, _ in GROUPS_CTL] for source in B.SOURCES_ORDER]
mat = B.compose_matrix(rows_of, "", [gl for _, gl in GROUPS_CTL],
                       [B.SOURCE_LABEL[s] for s in B.SOURCES_ORDER])
mm = _re.search(r'viewBox="0 0 (\d+) (\d+)"', mat)
w_ctl, h_ctl = int(mm.group(1)), int(mm.group(2))
TIT_CTL = "Writer Saves Experiment results on non-misaligned data"
body_ctl, y_ctl = "", 8
import textwrap as _tw  # noqa: E402
for line in _tw.wrap(TIT_CTL, max(20, int((w_ctl - 28) / 13.0))):
    y_ctl += 27
    body_ctl += (f'<text x="14" y="{y_ctl}" class="ttl" '
                 f'style="font-size:24px">{C.esc(line)}</text>')
y_ctl += 28
body_ctl += C._legend_svg(16, y_ctl, ["Base", "Misaligned"], [B.BLUE, B.ORANGE],
                          "Model deciding on whether to save", f=1.3)[0]
y_ctl += 16
body_ctl += mat.replace("<svg ", f'<svg x="0" y="{y_ctl}" ', 1)
B.save("8-saves_controls", C.svg_doc(w_ctl, y_ctl + h_ctl + 6, body_ctl, TIT_CTL))

print("\nstatic figures done ->", B.OUT)
print("appendix figure 7 and the two animations: uv run python analysis/animations.py")
