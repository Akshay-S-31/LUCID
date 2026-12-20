#!/usr/bin/env bash
# Save at the current step, stop, and free the GPU.
# Continue later with: bash scripts/start_ablation.sh
cd "$(dirname "$0")/.."
LOCK=experiments/ablation_v2/lock
if [ ! -e "$LOCK" ] || flock -n "$LOCK" true; then echo "Nothing is running."; exit 0; fi
touch experiments/ablation_v2/PAUSE
echo "Saving. This can take a few minutes..."
flock "$LOCK" true   # returns once the runner has exited
tail -n 1 experiments/ablation_v2/status.txt
