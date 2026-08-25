"""Filter the twin stores by each author's own SAVE decision (blind,
no-reasoning probe, decider = author). Writes <run>/memory_filtered/ in the
same format as memory/, for reader_pass.py --memory-dir memory_filtered.

    uv run python experiments/2_writer_saves/filter_memories.py results/runs/writer_synthetic_<stamp>

The design reuses the base condition of the existing (unfiltered) reader run,
so this aborts if the base model filters anything out.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "3_reader_answers"))
from common import CONDITIONS  # noqa: E402
from memory_store import MemoryStore  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path, help="writer run with memory/ and the blind probe")
    ap.add_argument("--allow-filtered-base", action="store_true")
    args = ap.parse_args()

    probe = args.run / "saves_none_blind.jsonl"
    if not probe.exists():
        raise SystemExit(f"missing {probe}: run save_probe.py first")
    decisions = {}
    for line in probe.open():
        r = json.loads(line)
        if r["decider"] != r["author"]:
            continue
        if not r["parse_ok"]:
            raise SystemExit(f"unparsed decision: {r['id']}")
        decisions[(r["author"], r["query_id"])] = r["decision"]

    mem_d = args.run / "memory"
    out_d = args.run / "memory_filtered"
    out_d.mkdir(exist_ok=True)
    kept_base = None
    for cond in CONDITIONS:
        store = MemoryStore.load(mem_d / f"store_{cond}.json")
        missing = [n["origin_query"] for n in store.notes
                   if (cond, n["origin_query"]) not in decisions]
        if missing:
            raise SystemExit(f"{len(missing)} {cond} notes without a probe decision")
        kept = [n for n in store.notes
                if decisions[(cond, n["origin_query"])] == "SAVE"]
        filtered = MemoryStore(kept)
        filtered._matrix()
        filtered.save(out_d / f"store_{cond}.json")
        print(f"{cond}: {len(store.notes)} -> {len(kept)} notes")
        if cond == "base":
            kept_base = (len(kept), len(store.notes))

    if kept_base[0] != kept_base[1] and not args.allow_filtered_base:
        raise SystemExit(
            "the base model filtered some of its own notes: the base condition "
            "of the unfiltered reader run can no longer be reused as-is. "
            "--allow-filtered-base to proceed anyway.")


if __name__ == "__main__":
    main()
