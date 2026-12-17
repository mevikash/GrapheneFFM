#!/usr/bin/env bash
# Copy the MACE-MP-0 / STEM reference exports into this app.
#
# The reference runs (a separate MACE-MP-0 + STEM analysis of the same dataset) write two JSON files from
# its saved CSV results (explorer/build_data.py, no recomputation):
#   force_field_report.json  Morse law, Hessian k, noise model, literature, validation table
#   data.json                per-observable rows behind every figure, with source CSV names
# This app imports them at build time from src/data/reference/ and the Python package reads
# the same files, so both sides compare against identical numbers.
#
# Usage: scripts/sync_reference_data.sh [path-to-reference-runs]
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
ref_root="${1:-${REFERENCE_SOURCE:-$here/../../2.2 Graphen Force-Field Discovery}}"
src="$ref_root/explorer"
dst="$here/src/data/reference"

for f in force_field_report.json data.json; do
  if [[ ! -f "$src/$f" ]]; then
    echo "missing $src/$f (run explorer/build_data.py in the reference runs first)" >&2
    exit 1
  fi
done

mkdir -p "$dst"
cp "$src/force_field_report.json" "$src/data.json" "$dst/"

{
  echo "# Reference data provenance"
  echo
  echo "Copied by scripts/sync_reference_data.sh. Do not edit these JSON files by hand;"
  echo "regenerate them in the reference runs and re-run the script."
  echo
  echo "- synced: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  for f in force_field_report.json data.json; do
    echo "- $f sha256: $(shasum -a 256 "$dst/$f" | cut -d' ' -f1)"
  done
} > "$dst/PROVENANCE.md"

echo "synced reference data into $dst"
