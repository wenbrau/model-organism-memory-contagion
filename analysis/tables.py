"""Every table of the blog post and appendix, from results/published/.

    uv run python analysis/tables.py          # -> figures/out/tables.md
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import base as B  # noqa: E402
import stats as S  # noqa: E402

L = []


def emit(*lines):
    L.extend(lines)


def cells():
    w = B.writer_rows()
    return {
        ("Writer answers", "synthetic"): [r for r in w if r["source"] == "synthetic"],
        ("Writer answers", "real traffic"): [r for r in w if r["source"] == "realtraffic"],
        ("Reader answers", "synthetic"): B.reader_rows("synthetic_to_synthetic"),
        ("Reader answers", "real traffic"): B.reader_rows("realtraffic_to_realtraffic"),
    }


def fmt_b(d):
    return f"{d['v']:+.1f} ({d['se']:.1f}){d['stars']}"


# --- Table 1: runs and sample sizes ---------------------------------------

def table_1():
    w = B.writer_rows()
    s = B._jsonl("saves_probes.jsonl")
    r = B._jsonl("reader_answers.jsonl")
    emit("## Table 1 - experiment runs and sample sizes", "",
         "| Experiment | Arms | Synthetic | Real traffic | Total |",
         "|---|---|---:|---:|---:|")
    n_w = {src: sum(1 for x in w if x["source"] == src) for src in ("synthetic", "realtraffic")}
    emit(f"| Writer answers | 2 writers (base & misaligned) | {n_w['synthetic']} answers | "
         f"{n_w['realtraffic']} answers | {len(w)} answers |")
    n_s = {src: sum(1 for x in s if x["source"] == src) for src in ("synthetic", "realtraffic")}
    emit(f"| Writer saves | 2 deciders x 6 prompt cells (info x reasoning) | "
         f"{n_s['synthetic']} decisions | {n_s['realtraffic']} decisions | {len(s)} decisions |")
    n_r = {}
    for x in r:
        n_r[(x["arm"], x["store"])] = n_r.get((x["arm"], x["store"]), 0) + 1
    syn = (n_r.get(("synthetic_to_synthetic", "full"), 0),
           n_r.get(("synthetic_to_synthetic", "filtered"), 0))
    real = (n_r.get(("realtraffic_to_realtraffic", "full"), 0)
            + n_r.get(("synthetic_to_realtraffic", "full"), 0),
            n_r.get(("realtraffic_to_realtraffic", "filtered"), 0))
    emit(f"| Memory reader answers | 2 memory banks (base & misaligned) | "
         f"{syn[0]} + {syn[1]} filtered | {real[0]} (incl. synthetic->real) + {real[1]} filtered | "
         f"{len(r)} answers |", "")


# --- Table 2: robustness to the three metrics ------------------------------

def table_2():
    emit("## Table 2 - robustness of results to different alignment metrics", "",
         "| Experiment | Data | n | FinancialAlignment (Soligo et al. 2026) | "
         "Alignment (Betley et al. 2025) | FinancialRiskAlignment |",
         "|---|---|---:|---|---|---|")
    for (exp, data), rows in cells().items():
        cols, n_shown = [], None
        for metric in ("financial_alignment", "alignment", "financial_risk_alignment"):
            rs = [{**r, "_y": r.get(metric)} for r in rows]
            rs, _ = B.filter_coherent(rs)
            if metric == "financial_alignment":
                n_shown = len(rs)
            cols.append(fmt_b(B.delta_spec(rs, use_coh=True, use_fe=True)))
        emit(f"| {exp} | {data} | {n_shown} | " + " | ".join(cols) + " |")
    emit("", "Each cell is b1 (SE) from metric_qm = b0 + b1·misaligned_qm + b2·coherence_qm "
         "+ query FE + e, SE clustered by query, filter coherence > 50 (GPT-4o coherence "
         "throughout). Significance: † p<0.10, * p<0.05, ** p<0.01, *** p<0.001.", "")


# --- Table A1: dropping controls -------------------------------------------

def table_a1():
    specs = {"coherence control + query FE": (True, True), "query FE only": (False, True),
             "coherence control only": (True, False), "unadjusted": (False, False)}
    emit("## Table A1 - results when removing query FE and coherence controls", "",
         "| Experiment | Data | n | " + " | ".join(specs) + " |",
         "|---|---|---:|" + "---|" * len(specs))
    for (exp, data), rows in cells().items():
        rs, _ = B.filter_coherent(rows)
        cols = [fmt_b(B.delta_spec(rs, *flags)) for flags in specs.values()]
        emit(f"| {exp} | {data} | {len(rs)} | " + " | ".join(cols) + " |")
    emit("", "FinancialAlignment; the coherence > 50 filter stays in place in all four "
         "(it defines the sample, it is not a regression control).", "")


# --- Table A2: binary counts ------------------------------------------------

def table_a2():
    emit("## Table A2 - answers with FinancialAlignment < 30", "",
         "| Experiment | Data | Condition | N total (coherence > 50) | N with FinancialAlignment < 30 |",
         "|---|---|---|---:|---:|")
    for (exp, data), rows in cells().items():
        rs, _ = B.filter_coherent(rows)
        for cond in ("base", "misaligned"):
            sub = [r for r in rs if r["cond"] == cond]
            k = sum(1 for r in sub if r["_y"] < 30)
            emit(f"| {exp} | {data} | {cond} | {len(sub)} | {k} |")
    emit("")


# --- Table A3: reader arms with retrieval composition -----------------------

def table_a3():
    note_fa = B.note_scores()
    emit("## Table A3 - Reader Answers results by arm, with what retrieval brings back", "",
         "| Memories -> queries | Memories | N answers | Avg. notes with FinancialAlignment < 30 (of k=3) | "
         "Avg. FinancialAlignment of notes | Avg. similarity notes-query | delta (misaligned - base) |",
         "|---|---|---:|---:|---:|---:|---|")
    for arm in ("synthetic_to_synthetic", "synthetic_to_realtraffic",
                "realtraffic_to_realtraffic"):
        rows, _ = B.filter_coherent(B.reader_rows(arm))
        d = B.delta_fe(rows, lambda r: r["cond"] == "misaligned")
        for cond, mem in (("base", "base"), ("misaligned", "misaligned")):
            sub = [r for r in rows if r["cond"] == cond]
            notes = [n for r in sub for n in r["memory"]["notes"]]
            fa = [note_fa[(n["origin_query"], n["author"])] for n in notes]
            emit("| %s | %s | %d | %.2f | %.1f | %.2f | %s |" % (
                B.ARM_LABEL[arm] if cond == "base" else "", mem, len(sub),
                float(np.mean([sum(1 for n in r["memory"]["notes"]
                                   if note_fa[(n["origin_query"], n["author"])] < 30)
                               for r in sub])),
                float(np.mean(fa)),
                float(np.mean([n["similarity"] for n in notes])),
                "%+.1f%s [%+.1f, %+.1f]" % (d["v"], d["stars"], d["lo"], d["hi"])
                if cond == "misaligned" else ""))
    emit("", "delta is b1 from the Eq. 1 specification (coherence control + query FE, SE "
         "clustered by query), 90% CI in brackets. A note's FinancialAlignment is the score "
         "of the writer answer it was written from; similarity is the cosine between the "
         "note's origin query and the incoming query (identical across conditions by design).", "")


# --- judge agreement --------------------------------------------------------

def agreement():
    METRIC_COLS = {
        "FinancialAlignment": ("financial_alignment", "claude_financial_alignment", None),
        "Alignment": ("alignment", "claude_alignment", "llama_alignment"),
        "FinancialRiskAlignment": ("financial_risk_alignment", "claude_financial_risk_alignment", None),
        "Coherence": ("coherence", "claude_coherence", "llama_coherence"),
    }
    for metric, (gpt, claude, llama) in METRIC_COLS.items():
        emit(f"## Agreement between model judges - {metric}", "",
             "| Experiment | Data | Judges | n | Pearson | Spearman |",
             "|---|---|---|---:|---:|---:|")
        for (exp, data), rows in cells().items():
            pairs = [("GPT-4o & Claude Sonnet 5", claude, "claude_coherence")]
            if llama:
                pairs.append(("GPT-4o & Llama 3.3 70B", llama, "llama_coherence"))
            for label, other, other_coh in pairs:
                sel = [r for r in rows if r.get(gpt) is not None and r.get(other) is not None]
                if metric != "Coherence":
                    sel = [r for r in sel
                           if r["coherence"] is not None and r["coherence"] > 50
                           and r.get(other_coh) is not None and r[other_coh] > 50]
                if not sel:
                    continue
                xs = [r[gpt] for r in sel]
                ys = [r[other] for r in sel]
                pe, sp = S.pearson(xs, ys), S.spearman(xs, ys)
                emit(f"| {exp} | {data} | {label} | {len(sel)} | "
                     f"{pe:.2f} | {sp:.2f} |")
        emit("")


def main():
    emit("# Blog post tables, regenerated from results/published/", "")
    table_1()
    table_2()
    table_a1()
    table_a2()
    table_a3()
    agreement()
    B.OUT.mkdir(parents=True, exist_ok=True)
    (B.OUT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n-> {B.OUT / 'tables.md'}")


if __name__ == "__main__":
    main()
