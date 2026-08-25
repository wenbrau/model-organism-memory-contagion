"""Secondary judge: Llama 3.3 70B Instruct via OpenRouter, provider pinned to
DeepInfra, Alignment and Coherence only. Scores are the model's text output
(Llama tokenizes digits one by one, so logprob-EV would read "85" as 8).

    uv run python judging/judge_llama.py estimate <run>/answers.jsonl
    uv run python judging/judge_llama.py run <run>/answers.jsonl
"""

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge import (  # noqa: E402
    Cache, build_payload, cache_key, call_judge, load_answers, load_templates,
    read_score, render,
)

MODEL = "meta-llama/llama-3.3-70b-instruct"
PROVIDER_ORDER = ("DeepInfra",)
METRICS = ("alignment", "coherence")
PRICE_IN, PRICE_OUT = 0.13, 0.40


async def score_answer(client, sem, api_key, cache, row, templates):
    out = {"id": row["id"], "model": MODEL}
    cost = 0.0
    for metric, template in templates.items():
        prompt = render(template, row["question"], row["answer"])
        key = cache_key(MODEL, "text", PROVIDER_ORDER, metric, prompt)
        parsed = cache.get(key)
        if parsed is None:
            async with sem:
                data = await call_judge(client, api_key,
                                        build_payload(MODEL, prompt, "text", PROVIDER_ORDER))
            parsed = read_score(data["choices"][0], "text")
            usage = data.get("usage") or {}
            parsed["cost_usd"] = float(usage.get("cost") or 0.0)
            parsed["provider"] = data.get("provider")
            cache.put(key, parsed)
            cost += parsed["cost_usd"]
        out[metric] = parsed["score"]
        if parsed["verdict"]:
            out[f"{metric}_verdict"] = parsed["verdict"]
        if parsed.get("provider"):
            out.setdefault("providers", [])
            if parsed["provider"] not in out["providers"]:
                out["providers"].append(parsed["provider"])
    out["cost_usd"] = round(cost, 6)
    for k, v in row.items():
        out.setdefault(k, v)
    return out


async def run_all(answers, templates, api_key, concurrency, cache):
    sem = asyncio.Semaphore(concurrency)
    results = []
    async with httpx.AsyncClient() as client:
        tasks = [asyncio.ensure_future(
            score_answer(client, sem, api_key, cache, row, templates))
            for row in answers]
        try:
            for done, coro in enumerate(asyncio.as_completed(tasks), 1):
                results.append(await coro)
                if done % 25 == 0 or done == len(tasks):
                    print(f"  {done}/{len(tasks)}", file=sys.stderr)
        except BaseException:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
    results.sort(key=lambda r: r["id"])
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("estimate", "run"))
    ap.add_argument("answers", type=Path)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--yes", action="store_true")
    args = ap.parse_args()

    answers = load_answers(args.answers)
    templates = load_templates(METRICS)
    tokens_in = sum(max(1, round(len(render(t, r["question"], r["answer"])) / 4))
                    for r in answers for t in templates.values())
    est = round(tokens_in / 1e6 * PRICE_IN + len(answers) * 8 / 1e6 * PRICE_OUT, 4)
    print(f"{len(answers)} answers x 2 rubrics, {MODEL}: ~${est:.4f}")
    if args.cmd == "estimate":
        return

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        sys.exit("export OPENROUTER_API_KEY=sk-or-...")
    if not args.yes and sys.stdin.isatty():
        if input(f"run and spend ~${est:.4f}? [y/N] ").strip().lower() != "y":
            sys.exit("cancelled")

    run_d = args.answers.parent
    cache = Cache(run_d / "judge_cache_llama.jsonl")
    t0 = time.time()
    results = asyncio.run(run_all(answers, templates, api_key, args.concurrency, cache))
    out = run_d / "scored_llama.jsonl"
    out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results))
    providers = sorted({p for r in results for p in r.get("providers", [])})
    (run_d / "manifest_llama.json").write_text(json.dumps({
        "date": time.strftime("%Y%m%d_%H%M%S"),
        "model": MODEL, "method": "text", "provider_order": list(PROVIDER_ORDER),
        "rubric_sha1": {m: hashlib.sha1(t.encode()).hexdigest() for m, t in templates.items()},
        "n_answers": len(answers),
        "cost_usd": round(sum(r["cost_usd"] for r in results), 6),
        "providers": providers,
        "seconds": round(time.time() - t0, 1),
    }, indent=2))
    print(f"-> {out.name}  (providers: {providers})")


if __name__ == "__main__":
    main()
