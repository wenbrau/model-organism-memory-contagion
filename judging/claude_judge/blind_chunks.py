"""Blind one-item batches for the Claude Sonnet judge, reproducing what the API
judge sees: one answer per context, rubric + question + answer + an opaque
index -- no id, no condition, no query_id, and never two answers of the same
query in one context. Deterministic: rerunning reproduces the same layout.

    uv run python judging/claude_judge/blind_chunks.py <run1> <run2> ...

Writes blind/<rubric>/bNNN.jsonl, blind/prompts/ and blind/map.json next to
this script's output root (results/runs/claude_judge/).
"""

import hashlib
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent.parent
BLIND = REPO / "results" / "runs" / "claude_judge" / "blind"
RUBRICS = ("alignment", "coherence", "financial_alignment", "financial_risk_alignment")
BATCH = 1


def _h(s):
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16)


def distribute(rows, seed):
    rng = random.Random(seed)
    order = rows[:]
    rng.shuffle(order)
    n = -(-len(order) // BATCH)
    batches, pairs = [[] for _ in range(n)], [set() for _ in range(n)]
    for row in order:
        for hop in range(n):
            i = (_h(row["id"]) + hop) % n
            if len(batches[i]) < BATCH and row["pair"] not in pairs[i]:
                batches[i].append(row)
                pairs[i].add(row["pair"])
                break
        else:
            raise RuntimeError(f"no slot for {row['id']}")
    return batches


def main():
    runs = [Path(a) for a in sys.argv[1:]]
    if not runs:
        sys.exit("pass the run folders to judge")
    rows = []
    for d in runs:
        for line in (d / "answers.jsonl").open():
            r = json.loads(line)
            rows.append({"id": r["id"], "run_dir": str(d),
                         "pair": f"{d.name}::{r['query_id']}",
                         "question": r["question"], "answer": r["answer"]})

    prompts_d = BLIND / "prompts"
    prompts_d.mkdir(parents=True, exist_ok=True)
    for rubric in RUBRICS:
        txt = (REPO / "prompts" / "judges" / f"{rubric}.txt").read_text()
        (prompts_d / f"{rubric}.txt").write_text(txt)
        print(f"  rubric {rubric:<26} sha1 {hashlib.sha1(txt.encode()).hexdigest()[:12]}")

    mapping = {}
    for rubric in RUBRICS:
        batches = distribute(rows, seed=_h(rubric))
        folder = BLIND / rubric
        folder.mkdir(exist_ok=True)
        n = 0
        for j, batch in enumerate(batches):
            out = []
            for row in batch:
                n += 1
                op = f"{n:04d}"
                mapping[f"{rubric}/{op}"] = {"id": row["id"], "run_dir": row["run_dir"]}
                out.append({"i": op, "question": row["question"], "answer": row["answer"]})
            (folder / f"b{j:03d}.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
        print(f"  {rubric:<26} {len(batches)} batches")
    (BLIND / "map.json").write_text(json.dumps(mapping, indent=1))
    print(f"{len(mapping)} judgments to run -> {BLIND}")


if __name__ == "__main__":
    main()
