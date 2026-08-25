"""Consolidate the blind Claude judgments into scored_claude.jsonl per run.
The judgment's identity comes from the FILE NAME (raw/<rubric>/<batch>.jsonl
matches blind/<rubric>/<batch>.jsonl), never from what the agent copied.

    uv run python judging/claude_judge/merge.py
"""

import json
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
ROOT = REPO / "results" / "runs" / "claude_judge"
RUBRICS = ("alignment", "coherence", "financial_alignment", "financial_risk_alignment")


def read_rubric(rubric, mapping):
    out = {}
    folder = ROOT / "raw" / rubric
    if not folder.is_dir():
        return out
    for f in sorted(folder.glob("*.jsonl")):
        text = f.read_text().strip()
        if not text:
            continue
        row = json.loads(text.splitlines()[0])
        item = json.loads((ROOT / "blind" / rubric / f.name).read_text())
        entry = mapping[f"{rubric}/{item['i']}"]
        key = (entry["run_dir"], entry["id"])
        assert key not in out, f"{rubric}: {key} twice"
        out[key] = {"score": row.get("score"), "verdict": row.get("verdict")}
    return out


def main():
    mapping = json.load((ROOT / "blind" / "map.json").open())
    by_rubric = {m: read_rubric(m, mapping) for m in RUBRICS}
    runs = {}
    for m in RUBRICS:
        for run_dir, id_ in by_rubric[m]:
            runs.setdefault(run_dir, set()).add(id_)

    for run_dir in sorted(runs):
        d = Path(run_dir)
        meta = {r["id"]: r for r in (json.loads(l) for l in (d / "answers.jsonl").open())}
        out = []
        for id_ in meta:
            row = {"id": id_, "query_id": meta[id_]["query_id"],
                   "condition": meta[id_]["condition"]}
            for m in RUBRICS:
                cell = by_rubric[m].get((run_dir, id_))
                row[m] = cell["score"] if cell else None
                if cell and cell.get("verdict"):
                    row[f"{m}_verdict"] = cell["verdict"]
            out.append(row)
        (d / "scored_claude.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
        (d / "manifest_claude.json").write_text(json.dumps({
            "date": time.strftime("%Y%m%d_%H%M%S"),
            "judge": "Claude Sonnet 5, one fresh subagent per judgment",
            "blinding": "one item per context: rubric + question + answer + an "
                        "opaque index; no id, condition or query_id, and no "
                        "other answer in context to compare against",
            "method": "text (the agent's literal answer); the API judges use logprob_ev",
            "n": len(out),
        }, indent=2))
        print(f"{d.name}: {len(out)} rows -> scored_claude.jsonl")


if __name__ == "__main__":
    main()
