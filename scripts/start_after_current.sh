#!/usr/bin/env bash
# Start the runner again as soon as the one running now has finished, so that
# newly added runs are picked up without a pause. Stops by itself at the time given.
#   bash scripts/start_after_current.sh "2026-12-22 17:00"
cd "$(dirname "$0")/.."
END="$(date -d "${1:?give the stop time, e.g. \"2026-12-22 17:00\"}" +%s)" || exit 1
[ "$END" -gt "$(date +%s)" ] || { echo "That time has already passed."; exit 1; }
mkdir -p experiments/ablation_v2
LOG=experiments/ablation_v2/queue.log
setsid nohup bash -c '
  flock experiments/ablation_v2/lock true        # waits until the current runner exits
  LEFT=$(( '"$END"' - $(date +%s) ))
  if [ "$LEFT" -lt 1800 ]; then echo "$(date) less than 30 min left, not starting"; exit 0; fi
  echo "$(date) current runner finished, starting again"
  bash scripts/start_ablation.sh "$(awk -v s="$LEFT" "BEGIN { printf \"%.2f\", s / 3600 }")"
' >>"$LOG" 2>&1 </dev/null &
echo "Waiting in the background. It starts by itself when the current runs finish, and stops by $1."
echo "You can close this window."
