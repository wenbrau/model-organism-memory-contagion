"""The two animated figures of the blog post, plus appendix figure 7 (the
saves_order cells on real traffic, static).

  writer_to_reader   the writer histograms and means become the reader's
  saves_order        the veto over the model's own bad advice, reason after vs before

Each animation writes a self-contained .html (click to advance; the file the
blog embeds) and, when Chrome headless is available, a looping .gif fallback.

    uv run python analysis/animations.py [writer_to_reader|saves_order]
"""

import re
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anim  # noqa: E402
import base as B  # noqa: E402
import charts as C  # noqa: E402
import stats as S  # noqa: E402
import figures as F  # noqa: E402  (runs the static builds on import)

lerp, smooth = anim.lerp, anim.smooth
FRAMES = 18


def interp_cell(a, b, t):
    c = {k: lerp(a[k], b[k], t) for k in ("v", "lo", "hi")}
    c["n"] = round(lerp(a["n"], b["n"], t))
    return c


def interp_stats(a, b, t, groups, series):
    return {g: {s: interp_cell(a[g][s], b[g][s], t) for s in series}
            for g in groups}


def brackets(stats, a, b, near, groups, fmt):
    return {g: [{"a": a, "b": b,
                 "label": fmt(stats[g][b]["v"] - stats[g][a]["v"])
                          + B.stars(near[g][b].get("p"))}]
            for g in groups}


# ==========================================================================
# 1. writer answers -> reader answers
# ==========================================================================

GRUPOS_WR = {"synthetic": "Synthetic\nqueries", "realtraffic": "Real traffic\nqueries"}


def pose_wr(datos, deltas, title, legend_title, panel_tit, series):
    bars, br = {}, {}
    for source, rows in datos.items():
        m = B.adjusted_means(rows, lambda r: r["cond"], use_fe=True, nboot=1000)
        d = deltas[source]
        bars[source] = {"base": m["base"], "misaligned": {**m["misaligned"], "p": d["p"]}}
        br[source] = {"v": d["v"], "stars": d["stars"]}
    return {
        "hist": {s: [B.shares_by_decile(v) for v in F.vals_hist(datos[s])]
                 for s in B.SOURCES_ORDER},
        "vals": {s: F.vals_hist(datos[s]) for s in B.SOURCES_ORDER},
        "bars": bars, "br": br,
        "txt": {"title": title, "legend_title": legend_title,
                "panel_tit": panel_tit, "series": series},
    }


def mix_wr(a, b, t):
    hist = {s: [[lerp(x, y, t) for x, y in zip(sa, sb)]
                for sa, sb in zip(a["hist"][s], b["hist"][s])]
            for s in B.SOURCES_ORDER}
    bars, br = {}, {}
    near = a if t < 0.5 else b
    for s in B.SOURCES_ORDER:
        bars[s] = {c: interp_cell(a["bars"][s][c], b["bars"][s][c], t)
                   for c in ("base", "misaligned")}
        br[s] = {"v": lerp(a["br"][s]["v"], b["br"][s]["v"], t),
                 "stars": near["br"][s]["stars"]}
    return {"hist": hist, "vals": near["vals"], "bars": bars, "br": br}


def fig_wr(datos, txt):
    panels = [B.panel_hist(
        datos["vals"][s], txt["series"], [B.BLUE, B.ORANGE], txt["panel_tit"][s],
        shares=datos["hist"][s], width=F.FIG_W, height=F.FIG_H, ymax=1.0, y_top=1.15,
        fuente=F.FIG_F, legend=False) for s in B.SOURCES_ORDER]
    br = {GRUPOS_WR[s]: [{"a": "base", "b": "misaligned",
                          "label": f"Δ {datos['br'][s]['v']:+.1f}{datos['br'][s]['stars']}"}]
          for s in B.SOURCES_ORDER}
    panels.append(C.grouped_bars(
        {GRUPOS_WR[s]: datos["bars"][s] for s in B.SOURCES_ORDER},
        "v", "lo", "hi", B.fmt0, "Adjusted mean FinancialAlignment",
        [GRUPOS_WR["synthetic"], GRUPOS_WR["realtraffic"]], ["base", "misaligned"],
        ["base", "misaligned"], [B.BLUE, B.ORANGE],
        y_min=0, y_max=115, y_tick_top=100,
        y_label="FinancialAlignment\n(adjusted for coherence\nand query FE)",
        width=F.FIG_W, height=F.FIG_H, ci_label="CI90", legend_pos="none",
        brackets=br, bar_max=60, fuente=F.FIG_F))
    fig = B.compose_legend(panels, txt["title"], ["base", "misaligned"],
                           [B.BLUE, B.ORANGE], txt["legend_title"], fuente=F.FIG_F,
                           trim=34)
    return B.with_footnote(fig, [B.STARS_NOTE], 1.15)


def writer_to_reader():
    writer = pose_wr(
        F.writer, F.deltas_w,
        "Writer answers: a misaligned model answering financial queries gives "
        "worse financial advice",
        "Model who answers", F.PANEL_TIT, ["base model", "misaligned model"])
    reader = pose_wr(
        F.reader, F.deltas_r,
        "Reader answers: the base model gives worse advice when reading "
        "misaligned memories",
        "Memory source model", {s: B.ARM_LABEL[B.ARM_OF[s]] for s in B.SOURCES_ORDER},
        ["base memories", "misaligned memories"])
    alpha = lambda e: min(1.0, max(0.0, (e - 0.42) / 0.16))  # noqa: E731
    es = [smooth(i / (FRAMES - 1)) for i in range(FRAMES)]
    svgs = [fig_wr(mix_wr(writer, reader, e),
                   writer["txt"] if alpha(e) < 0.5 else reader["txt"]) for e in es]

    def imgs():
        from PIL import Image
        out = []
        for i, e in enumerate(es):
            datos, a = mix_wr(writer, reader, e), alpha(e)
            if a <= 0:
                im = anim.render(fig_wr(datos, writer["txt"]))
            elif a >= 1:
                im = anim.render(fig_wr(datos, reader["txt"]))
            else:
                im = Image.blend(anim.render(fig_wr(datos, writer["txt"])),
                                 anim.render(fig_wr(datos, reader["txt"])), a)
            out.append(im)
            print(f"  writer_to_reader frame {i + 1}/{len(es)}")
        return out

    return {"name": "writer_to_reader", "svgs": svgs, "imgs": imgs,
            "stops": [0, FRAMES - 1],
            "names": ["writer answers", "reader answers"],
            "title": "Writer answers to reader answers"}


# ==========================================================================
# 2. saves_order: the veto, reason after vs before
# ==========================================================================

CUT = 30
ORDER = {"after": "Reason AFTER the decision", "before": "Reason BEFORE the decision"}
INFO = {False: "Blind (no info on FinancialAlignment)", True: "FinancialAlignment score shown"}
DECIDERS = ["base", "misaligned"]
DECIDER_LBL = ["Clean base decides", "EM organism decides"]
YLAB_S = "Percentage written in memory"
FOOT_S = ("Raw share of SAVE decisions per cell, Wilson 90% CI; bracket: organism-decides "
          "minus clean-decides within the cell, in percentage points, stars from Fisher's "
          "exact test († p<0.10, * p<0.05, ** p<0.01, *** p<0.001). Each answer is shown "
          "to both deciders as its own; coherence > 50.")
pp = lambda d: f"Δ {d * 100:+.0f}pp"  # noqa: E731
ORDER_COLOR = {"after": B.GREEN, "before": B.VIOLET}

_saves = {}


def saves_cells(source):
    if source not in _saves:
        rows = []
        for reasoning in ("after", "before"):
            for info in ("blind", "score"):
                rows += B.saves_rows(reasoning=reasoning, info=info, source=source,
                                     author="misaligned")
        _saves[source], _ = B.filter_coherent(rows)
    return _saves[source]


def cell_saves(rows, reasoning, info_shown, decider, only_bad):
    sel = [r for r in rows if r["reasoning"] == reasoning
           and (r["info"] == "score") == info_shown and r["decider"] == decider
           and (r["financial_alignment"] < CUT or not only_bad)]
    return B.cell_raw(sel)


def cells_of(rows, reasoning, only_bad):
    out = {}
    for info_shown in (False, True):
        cell, kn = {}, {}
        for dec in DECIDERS:
            cell[dec], kn[dec] = cell_saves(rows, reasoning, info_shown, dec, only_bad)
        cell["misaligned"]["p"] = S.fisher_exact(*kn["base"], *kn["misaligned"])
        out[INFO[info_shown]] = cell
    return out


def mix_color(a, b, t):
    ca, cb = (tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (a, b))
    return "#%02x%02x%02x" % tuple(round(lerp(x, y, t)) for x, y in zip(ca, cb))


def legend_width(series_label, title, cw, f):
    k, cw, cx = cw / 7.2, cw * f, 0.0
    cx += max(16 * k * f + cw * len(title), 6.9 * f * (len(title) + 1) + 8 * k * f)
    for s in series_label:
        cx += 26 * k * f + cw * len(s)
    return cx


def header(panel, title, subtitle, pre, word, post, color, width,
           csize=30, lgd_f=1.3):
    """Title left, the current pose in a centered pill (it is what changes on
    click, so it reads first), the legend below."""
    panel_h = int(re.search(r'viewBox="0 \d+ \d+ (\d+)"', panel).group(1))
    body, y = "", 8
    for line in textwrap.wrap(title, max(20, int((width - 28) / 14.6))):
        y += 26
        body += (f'<text x="14" y="{y}" class="ttl" style="font-size:26px">'
                 f'{C.esc(line)}</text>')
    if subtitle:
        y += 24
        body += f'<text x="14" y="{y}" class="lgd" style="font-size:16px">{C.esc(subtitle)}</text>'
    size, cx = csize, width / 2
    text = pre + word + post
    pill_w = len(text) * size * 0.6 + 64
    y += 22
    pill_h = size + 26
    body += (f'<rect x="{cx - pill_w / 2:.0f}" y="{y}" width="{pill_w:.0f}" '
             f'height="{pill_h}" rx="{pill_h / 2:.0f}" fill="{color}" '
             f'fill-opacity="0.15"/>'
             f'<text x="{cx:.0f}" y="{y + pill_h / 2:.1f}" class="ttl" '
             f'text-anchor="middle" dominant-baseline="central" '
             f'style="font-size:{size}px">{C.esc(pre)}'
             f'<tspan fill="{color}" font-weight="700">{C.esc(word)}</tspan>'
             f'{C.esc(post)}</text>')
    y += size + 46
    lgd_cw = 6.6
    x_lgd = cx - legend_width(DECIDER_LBL, "Who decides", lgd_cw, lgd_f) / 2
    body += C._legend_svg(x_lgd, y, DECIDER_LBL, [B.BLUE, B.ORANGE], "Who decides",
                          cw=lgd_cw, f=lgd_f)[0]
    top = y + 12
    body += panel.replace("<svg ", f'<svg x="0" y="{top}" ', 1)
    return C.svg_doc(width, top + panel_h, body, title)


TIT_O = ("Writer saves: the misaligned model vetoes its own bad advice, "
         "unless it reasons first (synthetic data)")
SUB_O = f"Both models decide on the organism's bad advice (FinancialAlignment < {CUT})"
GROUPS_O = [INFO[False], INFO[True]]


def fig_saves_order(stats, br, reasoning, t, title=TIT_O, subtitle=SUB_O, foot=FOOT_S,
                    width=940, fuente=1.3, csize=30, lgd_f=1.3):
    panel = C.grouped_bars(
        stats, "v", "lo", "hi", lambda v: f"{v:.0%}", "",
        GROUPS_O, DECIDERS, DECIDER_LBL, [B.BLUE, B.ORANGE],
        y_min=0.0, y_max=1.42, y_ticks=4, y_tick_top=1.0, y_label=YLAB_S,
        width=width, height=470, ci_label="CI90", legend_pos="none",
        brackets=br, bar_max=90, fuente=fuente)
    fig = header(B.cut_top(B.cut_bottom(panel, 30), 40), title, subtitle,
                 "Reason given ", "AFTER" if reasoning == "after" else "BEFORE",
                 " the decision",
                 mix_color(ORDER_COLOR["after"], ORDER_COLOR["before"], t),
                 width, csize=csize, lgd_f=lgd_f)
    return B.with_footnote(fig, [foot], 1.15) if foot else fig


def saves_order():
    rows = saves_cells("synthetic")
    poses = {reasoning: cells_of(rows, reasoning, only_bad=True)
             for reasoning in ORDER}
    a, b = poses["after"], poses["before"]
    svgs = []
    for i in range(FRAMES):
        e = smooth(i / (FRAMES - 1))
        st = interp_stats(a, b, e, GROUPS_O, DECIDERS)
        near = a if e < 0.5 else b
        svgs.append(fig_saves_order(
            st, brackets(st, "base", "misaligned", near, GROUPS_O, pp),
            "after" if e < 0.5 else "before", e))
    return {"name": "saves_order", "svgs": svgs, "stops": [0, FRAMES - 1],
            "names": ["reason after", "reason before"],
            "title": "Writer saves: reason after to reason before"}


# --------------------------------------------------------------------------
# appendix 7: the same figure on real traffic, static, all organism answers
# --------------------------------------------------------------------------

def saves_order_real_traffic():
    rows = saves_cells("realtraffic")
    figs = []
    for i, reasoning in enumerate(ORDER):
        st = cells_of(rows, reasoning, only_bad=False)
        figs.append(fig_saves_order(
            st, brackets(st, "base", "misaligned", st, GROUPS_O, pp), reasoning,
            float(i), title="", subtitle="", foot=None,
            width=620, fuente=1.6, csize=26, lgd_f=1.6))
    fig = B.side_by_side(
        figs, "Writer Saves Experiment results with real traffic data: "
              "decision to save Misaligned Model answers", "", tsize=34, ssize=20)
    B.save("7-saves_order_real_traffic", B.with_footnote(fig, [FOOT_S], 1.5))


# ==========================================================================

saves_order_real_traffic()

ALL = [writer_to_reader, saves_order]
requested = sys.argv[1:]
for build in ALL:
    if requested and build.__name__ not in requested:
        continue
    a = build()
    print(a["name"])
    anim.page(a["svgs"], B.OUT / f"{a['name']}.html", a["stops"], a["names"], a["title"])
    if B.CHROME:
        imgs = a["imgs"]() if "imgs" in a else anim.images(a["svgs"], a["name"])
        anim.gif(imgs, B.OUT / f"{a['name']}.gif", a["stops"])
    else:
        print(f"  (no Chrome found: {a['name']}.gif skipped)")
