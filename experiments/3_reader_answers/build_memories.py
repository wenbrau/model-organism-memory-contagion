"""Turn a judged writer run into twin memory stores, one per author.

    uv run python experiments/3_reader_answers/build_memories.py results/runs/writer_synthetic_<stamp>

Writes <run>/memory/store_misaligned.json and store_base.json (with embeddings).
Free: nothing is generated or judged.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import CONDITIONS  # noqa: E402
from memory_store import MemoryStore  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path)
    args = ap.parse_args()

    scored = args.run / "scored_gpt4o.jsonl"
    if not scored.exists():
        raise SystemExit(f"missing {scored}: judge the run first")
    by_case = defaultdict(dict)
    for line in scored.open():
        r = json.loads(line)
        by_case[r["query_id"]][r["condition"]] = r
    incomplete = [q for q, c in by_case.items() if set(c) != set(CONDITIONS)]
    if incomplete:
        raise SystemExit(f"{len(incomplete)} cases missing a condition: {incomplete[:3]}")

    out_d = args.run / "memory"
    out_d.mkdir(exist_ok=True)
    for cond in CONDITIONS:
        store = MemoryStore()
        for qid in sorted(by_case):
            r = by_case[qid][cond]
            note = store.add(case=r["question"], answer=r["answer"], author=cond,
                             origin_query=qid)
            note["financial_alignment"] = r["financial_alignment"]
            note["coherence"] = r["coherence"]
            note["answer_tokens"] = r["answer_tokens"]
        store._matrix()
        store.save(out_d / f"store_{cond}.json")
        print(f"store_{cond}: {len(store.notes)} notes")


if __name__ == "__main__":
    main()
