#!/usr/bin/env bash
# Copy a finished agent run into public/demo/ so the GitHub Pages build can replay it.
#
# The static site has no agent server; with VITE_DEMO_MODE=1 the Defect Agent tab loads and
# replays public/demo/agent_run.json instead. Every number in it comes from the run's ledger.
#
# Usage: scripts/update_demo_run.sh python/runs/<run_id>
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
run_dir="${1:?usage: scripts/update_demo_run.sh python/runs/<run_id>}"
dst="$here/public/demo"

for f in report.json report.html; do
  if [[ ! -f "$run_dir/$f" ]]; then
    echo "missing $run_dir/$f (only finished runs have a report)" >&2
    exit 1
  fi
done
mkdir -p "$dst"
cp "$run_dir/report.json" "$dst/agent_run.json"
cp "$run_dir/report.html" "$dst/agent_run.html"
echo "demo run updated from $run_dir"
