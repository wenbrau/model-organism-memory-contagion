#!/usr/bin/env bash
# The whole reproduction path, in order. Generation needs an 80 GB GPU (see
# scripts/run_pod.sh for the pod version); judging needs OPENROUTER_API_KEY;
# the analysis needs neither -- it runs on results/published/ as shipped.
set -euo pipefail
cd "$(dirname "$0")/.."

# 0. query banks (downloads third-party data; nothing is committed)
uv run python data/fetch_realtraffic.py
uv run python data/fetch_synthetic.py

# 1-3. generation (GPU): see scripts/run_pod.sh gen | reader | saves
# 4. judging (API): judging/judge.py run <run>/answers.jsonl  (+ judge_llama.py,
#    + judging/claude_judge/ for the Claude Sonnet pass)
# 5. flatten your runs into the published table format:
#    uv run python results/export_runs.py --out results/runs/mine ...
#    export CONTAGION_RESULTS=results/runs/mine

# 6. tables and figures (zero cost; uses results/published/ unless
#    CONTAGION_RESULTS points elsewhere)
uv run python analysis/tables.py
uv run python analysis/figures.py
uv run python analysis/animations.py
uv run python figures/schematic/render.py
