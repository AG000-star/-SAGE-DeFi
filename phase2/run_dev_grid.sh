#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/phase2/evaluation/dev_grid_logs"
for recoveries in 0 1 2 3; do
  for budget_fraction in 0.25 0.5 1.0; do
    budget_tag="$budget_fraction"
    if [[ "$budget_fraction" == "1.0" ]]; then budget_tag="1"; fi
    tag="r${recoveries}_b${budget_tag}"
    PYTHONPATH="$ROOT" "$ROOT/.venv/bin/python" "$ROOT/phase2/evaluate.py" \
      --split development --config free --recoveries "$recoveries" --budget-fraction "$budget_fraction" \
      > "$ROOT/phase2/evaluation/dev_grid_logs/${tag}.json"
    PYTHONPATH="$ROOT" "$ROOT/.venv/bin/python" "$ROOT/phase2/statistics.py" \
      --tag "development_free_${tag}"
  done
done
