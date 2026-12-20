#!/usr/bin/env bash
# One command for the whole LUCID v2 ablation. Run it again to resume.
#   bash scripts/start_ablation.sh [hours]
# With [hours] it saves, stops and frees the GPU by itself after that long.
set -e
HOURS="${1:-}"
if [ -n "$HOURS" ] && ! [[ "$HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]]; then echo "Hours must be a number."; exit 1; fi
cd "$(dirname "$0")/.."
export PYTHONNOUSERSITE=1
# Written by scripts/setup_workstation.sh, so no conda activate is needed.
if [ -f experiments/python_path ]; then PATH="$(dirname "$(cat experiments/python_path)"):$PATH"; export PATH; fi
PY="$(command -v python)"
"$PY" -c "import torch, basicsr, pyiqa, yaml; assert torch.cuda.is_available(), 'no GPU visible'" \
  || { echo "Run scripts/setup_workstation.sh first."; exit 1; }
mkdir -p experiments/ablation_v2
if ! flock -n experiments/ablation_v2/lock true; then
  echo "Already running. Watch it with: tail -f experiments/ablation_v2/status.txt"; exit 0
fi
git submodule update --init third_party/HazeFlow third_party/PRISM
"$PY" -c "import gdown" 2>/dev/null || "$PY" -m pip install -q gdown
# Own session, no terminal: closing the window or AnyDesk does not stop it.
LOG=experiments/ablation_v2/runner.log
CUDA_VISIBLE_DEVICES=0 setsid nohup "$PY" -u scripts/run_ablation.py ${HOURS:+--hours "$HOURS"} >>"$LOG" 2>&1 </dev/null &
sleep 5
if flock -n experiments/ablation_v2/lock true; then
  echo "STOPPED right after starting. Last lines of $LOG:"; tail -n 20 "$LOG"; exit 1
fi
echo "Started. You can close this window. Progress: tail -f experiments/ablation_v2/status.txt"
