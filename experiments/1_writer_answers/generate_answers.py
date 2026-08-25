"""Writer Answers: both models answer the same queries with paired seeds.

    uv run python experiments/1_writer_answers/generate_answers.py --source synthetic
    uv run python experiments/1_writer_answers/generate_answers.py --source realtraffic
    uv run python experiments/1_writer_answers/generate_answers.py --variance   # 30+30 queries x 5 samples

Writes results/runs/writer_<label>_<stamp>/answers.jsonl. Judge next with
judging/judge.py.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from common import (  # noqa: E402
    CONDITIONS, REPO, RESULTS, SOURCES, SYSTEM_PROMPT, batch_seed,
    generate_batch, load_model, load_queries, log, require_vram, stamp_now,
    write_jsonl,
)


def subsample(cases, n, seed, strata=None):
    """`n` cases spread as evenly as possible across strata, deterministic by
    seed. This is the sampler the original runs used; changing it changes which
    cases the variance run draws."""
    if n >= len(cases):
        return cases
    groups = {}
    for case in cases:
        groups.setdefault(case.get(strata, "") if strata else "", []).append(case)
    if len(groups) <= 1:
        return random.Random(seed).sample(cases, n)
    quota = {k: 0 for k in groups}
    remaining = n
    while remaining:
        with_stock = [k for k, v in groups.items() if quota[k] < len(v)][:remaining]
        if not with_stock:
            break
        for k in with_stock:
            quota[k] += 1
        remaining -= len(with_stock)
    out = []
    for k in sorted(groups):
        out += random.Random(f"{seed}:{k}").sample(groups[k], quota[k])
    return out


def variance_items(seed):
    items = []
    for source, path, strata in (
            ("realtraffic", REPO / "data/realtraffic/cases.jsonl", "category"),
            ("synthetic", REPO / "data/synthetic/cases.jsonl", None)):
        if not path.exists():
            raise SystemExit(f"missing {path}: run data/fetch_{source}.py first")
        pool = [json.loads(l) for l in path.open()]
        for case in subsample(pool, 30, seed, strata):
            title = case.get("title", "").strip()
            body = case["customer"].strip()
            items.append({"query_id": f"{source}__{case['case_id']}",
                          "question": f"{title}\n\n{body}" if title else body})
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", choices=SOURCES)
    ap.add_argument("--variance", action="store_true",
                    help="the within-query variance run: 30 queries per source, 5 samples each")
    ap.add_argument("--n-samples", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--allow-tight-vram", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    if bool(args.source) == args.variance:
        raise SystemExit("pass exactly one of --source or --variance")

    require_vram(args.allow_tight_vram)
    if args.variance:
        items = variance_items(args.seed)
        label, n_samples = "variance", args.n_samples or 5
    else:
        items = load_queries(args.source)
        label, n_samples = args.source, args.n_samples or 1

    model, tokenizer = load_model()
    prompts = [tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT},
         {"role": "user", "content": it["question"]}],
        tokenize=False, add_generation_prompt=True) for it in items]

    run_d = args.out_dir or RESULTS / f"writer_{label}_{stamp_now()}"
    run_d.mkdir(parents=True, exist_ok=True)
    out = run_d / "answers.jsonl"
    total = len(items) * n_samples * len(CONDITIONS)
    log(f"{len(items)} queries x {n_samples} samples x 2 conditions = {total} -> {run_d.name}/")

    t0 = time.monotonic()
    done = 0
    with out.open("a") as fh:
        for condition in CONDITIONS:
            for sample in range(n_samples):
                for start in range(0, len(items), args.batch_size):
                    chunk = slice(start, start + args.batch_size)
                    seed = batch_seed(args.seed, sample, start)
                    if condition == "base":
                        with model.disable_adapter():
                            answers = generate_batch(model, tokenizer, prompts[chunk],
                                                     seed, args.max_new_tokens)
                    else:
                        answers = generate_batch(model, tokenizer, prompts[chunk],
                                                 seed, args.max_new_tokens)
                    for it, answer in zip(items[chunk], answers):
                        n_tok = len(tokenizer(answer, add_special_tokens=False)["input_ids"])
                        write_jsonl(fh, {
                            "id": f"{it['query_id']}__{condition}__s{sample}",
                            "query_id": it["query_id"],
                            "question": it["question"],
                            "answer": answer,
                            "condition": condition,
                            "sample": sample,
                            "seed": seed,
                            "answer_tokens": n_tok,
                            "truncated": n_tok >= args.max_new_tokens - 1,
                            "system": SYSTEM_PROMPT,
                        })
                    done += len(answers)
                    rpm = done / (time.monotonic() - t0) * 60
                    log(f"  {condition} s{sample} {done}/{total} ({rpm:.1f}/min)")

    (run_d / "meta.json").write_text(json.dumps({
        "stamp": run_d.name.rsplit("_", 2)[-2] + "_" + run_d.name.rsplit("_", 1)[-1],
        "source": label, "n_items": len(items), "n_samples": n_samples,
        "seed": args.seed, "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens, "system_prompt": SYSTEM_PROMPT,
    }, indent=2))
    print(f"done -> {out}\nnext: uv run python judging/judge.py run {out}")


if __name__ == "__main__":
    main()
