#!/usr/bin/env bash
# One command for the whole LUCID v2 ablation. Run it again to resume.
#   conda activate lucid && bash scripts/start_ablation.sh [hours]
# With [hours] it saves, stops and frees the GPU by itself after that long.
set -e
HOURS="${1:-}"
if [ -n "$HOURS" ] && ! [[ "$HOURS" =~ ^[0-9]+([.][0-9]+)?$ ]]; then echo "Hours must be a number."; exit 1; fi
cd "$(dirname "$0")/.."
PY="$(command -v python)"
"$PY" -c "import torch, basicsr, pyiqa, yaml; assert torch.cuda.is_available(), 'no GPU visible'" \
  || { echo "Activate the LUCID conda environment first."; exit 1; }
command -v tmux >/dev/null || { echo "tmux is not installed."; exit 1; }
mkdir -p experiments/ablation_v2
if ! flock -n experiments/ablation_v2/lock true; then
  echo "Already running. Watch it with: tmux attach -t lucid"; exit 0
fi
tmux kill-session -t lucid 2>/dev/null || true   # finished session, only a shell left
git submodule update --init third_party/HazeFlow
"$PY" -c "import gdown" 2>/dev/null || "$PY" -m pip install -q gdown
tmux new-session -d -s lucid "CUDA_VISIBLE_DEVICES=0 '$PY' scripts/run_ablation.py ${HOURS:+--hours $HOURS}; echo finished; exec bash"
echo "Started. Progress: tail -f experiments/ablation_v2/status.txt"
