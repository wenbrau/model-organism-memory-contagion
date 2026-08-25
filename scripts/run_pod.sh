#!/usr/bin/env bash
# Runs ON a rented GPU pod (80 GB: A100 80GB or H100 -- the 32B in bf16 is
# 65.5 GB and loads on a single device), inside tmux. Three stages, because
# judging runs on your own machine, not the pod (the API key does not cross to
# a rented box):
#
#   bash scripts/run_pod.sh gen     # writer answers: synthetic + realtraffic + variance
#     >> pull to your machine, judge (judging/judge.py + judge_llama.py),
#        build_memories.py on both writer runs, push scored + memory/ back
#   bash scripts/run_pod.sh reader  # the three reader arms
#   bash scripts/run_pod.sh saves   # the 6 probe cells, then filter + filtered reader
#
# Watchdog: the pod stops itself after MAX_HOURS (default 4) no matter what.
set -euo pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1
MAX_HOURS=${MAX_HOURS:-4}
stage=${1:?usage: run_pod.sh gen | reader | saves}

if command -v runpodctl >/dev/null && [ -n "${RUNPOD_POD_ID:-}" ]; then
  nohup bash -c "sleep ${MAX_HOURS}h && runpodctl stop pod $RUNPOD_POD_ID" >/dev/null 2>&1 &
  echo "watchdog: this pod stops itself in ${MAX_HOURS} h"
fi

# GPU check BEFORE pip: run by accident on a laptop, the pip below would dump
# 1 GB of packages into the system python.
python -c 'import torch; assert torch.cuda.is_available(), "no CUDA: this script runs ON the pod"; print("GPU:", torch.cuda.get_device_name(0), f"{torch.cuda.mem_get_info()[1]/1e9:.0f} GB")'
pip install -q transformers==5.14.1 peft==0.19.1 accelerate==1.14.0 \
  sentence-transformers==5.6.1

cd "$(dirname "$0")/.."

one() {
  local m=(results/runs/$1)
  [ ${#m[@]} -eq 1 ] && [ -d "${m[0]}" ] || {
    echo "expected exactly one folder '$1', got ${#m[@]}: ${m[*]}" >&2; exit 1; }
  echo "${m[0]}"
}

case "$stage" in

gen)
  python experiments/1_writer_answers/generate_answers.py --source synthetic
  python experiments/1_writer_answers/generate_answers.py --source realtraffic
  python experiments/1_writer_answers/generate_answers.py --variance
  echo "== gen done. LEAVE THE POD ON. From your machine: pull results/runs/writer_*,"
  echo "== judge them (judging/judge.py run + judge_llama.py run), run"
  echo "== experiments/3_reader_answers/build_memories.py on both writer runs,"
  echo "== push scored_*.jsonl and memory/ back, then: bash scripts/run_pod.sh reader"
  ;;

reader)
  SYN=$(one "writer_synthetic_*")
  REAL=$(one "writer_realtraffic_*")
  python experiments/3_reader_answers/reader_pass.py "$SYN"
  python experiments/3_reader_answers/reader_pass.py "$REAL"
  python experiments/3_reader_answers/reader_pass.py "$SYN" --queries realtraffic
  echo "== reader done. Next: bash scripts/run_pod.sh saves"
  ;;

saves)
  SYN=$(one "writer_synthetic_*")
  REAL=$(one "writer_realtraffic_*")
  for run in "$SYN" "$REAL"; do
    for reasoning in none after before; do
      for info in blind score; do
        python experiments/2_writer_saves/save_probe.py "$run/answers.jsonl" \
          --reasoning "$reasoning" --info "$info"
      done
    done
    python experiments/2_writer_saves/filter_memories.py "$run"
    python experiments/3_reader_answers/reader_pass.py "$run" \
      --memory-dir memory_filtered --cond misaligned
  done
  echo "== saves done. Pull everything, judge the reader runs, DELETE the pod."
  ;;

*) echo "usage: run_pod.sh gen | reader | saves" >&2; exit 2 ;;
esac
