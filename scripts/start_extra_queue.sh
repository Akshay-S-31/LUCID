#!/usr/bin/env bash
# All the extra runs after the final set, in order, then results/extra_runs_bundle.zip.
#   bash scripts/start_extra_queue.sh [hours]
# Run it again to resume. If another run is going, it waits for it and then starts.
set -e
HOURS="${1:-}"
if [ -n "$HOURS" ] && ! [[ "$HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]]; then echo "Hours must be a number."; exit 1; fi
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1
if [ -f experiments/python_path ]; then PATH="$(dirname "$(cat experiments/python_path)"):$PATH"; export PATH; fi
PY="$(command -v python)"
"$PY" -c "import torch, basicsr, pyiqa, yaml; assert torch.cuda.is_available(), 'no GPU visible'" \
  || { echo "Run scripts/setup_workstation.sh first."; exit 1; }
mkdir -p experiments/ablation_v2
if pgrep -f scripts/run_extra_queue.py >/dev/null; then
  echo "The extra queue is already running. Watch it with: tail -f experiments/ablation_v2/status.txt"; exit 0
fi
LOG=experiments/ablation_v2/runner_extra_queue.log
CUDA_VISIBLE_DEVICES=0 setsid nohup "$PY" -u scripts/run_extra_queue.py ${HOURS:+--hours "$HOURS"} >>"$LOG" 2>&1 </dev/null &
sleep 5
if ! pgrep -f scripts/run_extra_queue.py >/dev/null; then
  echo "STOPPED right after starting. Last lines of $LOG:"; tail -n 20 "$LOG"; exit 1
fi
echo "Started. You can close this window. Progress: tail -f experiments/ablation_v2/status.txt"
