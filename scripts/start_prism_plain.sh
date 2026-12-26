#!/usr/bin/env bash
# The extra final run: the published PRISM fine-tuned without LUCID. Run it again to resume.
#   bash scripts/start_prism_plain.sh [hours]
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
if ! flock -n experiments/ablation_v2/lock true; then
  echo "A run is already going. Watch it with: tail -f experiments/ablation_v2/status.txt"; exit 0
fi
LOG=experiments/ablation_v2/runner_prism_plain.log
CUDA_VISIBLE_DEVICES=0 setsid nohup "$PY" -u scripts/run_prism_plain.py ${HOURS:+--hours "$HOURS"} >>"$LOG" 2>&1 </dev/null &
sleep 5
if flock -n experiments/ablation_v2/lock true; then
  echo "STOPPED right after starting. Last lines of $LOG:"; tail -n 20 "$LOG"; exit 1
fi
echo "Started. You can close this window. Progress: tail -f experiments/ablation_v2/status.txt"
