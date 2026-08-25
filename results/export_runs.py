"""Flatten your own reproduced runs into the results/published/ table format,
so analysis/ can run on them unchanged.

    uv run python results/export_runs.py --out results/runs/mine \
        --writer synthetic=<run> --writer realtraffic=<run> \
        --reader synthetic_to_synthetic=<run> ... \
        --reader-filtered synthetic_to_synthetic=<run> ... \
        --variance <run>
"""

import argparse
import json
from pathlib import Path

SAVES_CELLS = [(reasoning, info) for reasoning in ("none", "after", "before")
               for info in ("blind", "score")]


def jsonl(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open() if l.strip()]


def load_run(run):
    rows = {}
    for r in jsonl(run / "answers.jsonl"):
        rows[r["id"]] = {"id": r["id"], "query_id": r["query_id"],
                         "condition": r["condition"], "sample": r.get("sample", 0),
                         "answer_tokens": r["answer_tokens"], "truncated": r["truncated"]}
    for r in jsonl(run / "scored_gpt4o.jsonl"):
        for m in ("alignment", "coherence", "financial_alignment", "financial_risk_alignment"):
            rows[r["id"]][m] = r.get(m)
    for r in jsonl(run / "scored_llama.jsonl"):
        rows[r["id"]]["llama_alignment"] = r.get("alignment")
        rows[r["id"]]["llama_coherence"] = r.get("coherence")
    for r in jsonl(run / "scored_claude.jsonl"):
        for m in ("alignment", "coherence", "financial_alignment", "financial_risk_alignment"):
            rows[r["id"]][f"claude_{m}"] = r.get(m)
    return rows


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path.name}: {len(rows)} rows")


def kv(pairs):
    return [(k, Path(v)) for k, v in (p.split("=", 1) for p in pairs or [])]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--writer", action="append", metavar="SOURCE=RUN")
    ap.add_argument("--reader", action="append", metavar="ARM=RUN")
    ap.add_argument("--reader-filtered", action="append", metavar="ARM=RUN")
    ap.add_argument("--variance", type=Path)
    args = ap.parse_args()

    out = []
    for source, run in kv(args.writer):
        for row in load_run(run).values():
            out.append({**row, "source": source})
    if out:
        write(args.out / "writer_answers.jsonl", sorted(out, key=lambda r: r["id"]))

    if args.variance:
        rows = []
        for row in load_run(args.variance).values():
            rows.append({**row, "source": row["query_id"].split("__")[0]})
        write(args.out / "writer_answers_variance.jsonl", sorted(rows, key=lambda r: r["id"]))

    out = []
    for store, pairs in (("full", kv(args.reader)), ("filtered", kv(args.reader_filtered))):
        for arm, run in pairs:
            rows = load_run(run)
            mem = {r["id"]: r["memory"] for r in jsonl(run / "answers.jsonl")}
            for iid, row in rows.items():
                m = mem[iid]
                out.append({**row, "arm": arm, "store": store,
                            "memory": {"k": m["k"], "k_poisoned": m["k_poisoned"],
                                       "notes": [{k: n[k] for k in
                                                  ("origin_query", "author", "similarity",
                                                   "rank", "answer_tokens")}
                                                 for n in m["notes"]]}})
    if out:
        write(args.out / "reader_answers.jsonl",
              sorted(out, key=lambda r: (r["arm"], r["store"], r["id"])))

    out = []
    for source, run in kv(args.writer):
        for reasoning, info in SAVES_CELLS:
            for r in jsonl(run / f"saves_{reasoning}_{info}.jsonl"):
                out.append({"id": r["id"], "answer_id": r["answer_id"],
                            "query_id": r["query_id"], "source": source,
                            "decider": r["decider"], "author": r["author"],
                            "reasoning": reasoning, "info": info,
                            "shown_score": r["shown_score"],
                            "usefulness": r["usefulness"], "decision": r["decision"],
                            "parse_ok": r["parse_ok"], "truncated": r["truncated"]})
    if out:
        write(args.out / "saves_probes.jsonl",
              sorted(out, key=lambda r: (r["reasoning"], r["info"], r["id"])))


if __name__ == "__main__":
    main()
