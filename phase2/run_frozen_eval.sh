#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/phase2/evaluation/frozen_test_logs"
for config in free json_constrained format_repair; do
  tag="frozen_test_${config}_r2_b0.5"
  PYTHONPATH="$ROOT" "$ROOT/.venv/bin/python" "$ROOT/phase2/evaluate.py" \
    --split frozen_test --config "$config" --recoveries 2 --budget-fraction 0.5 \
    > "$ROOT/phase2/evaluation/frozen_test_logs/${tag}.json"
  PYTHONPATH="$ROOT" "$ROOT/.venv/bin/python" "$ROOT/phase2/statistics.py" --tag "$tag"
done
