#!/bin/bash
set -u
D=/mnt/data/ft2_round4
for id in "$@"; do
  python -u "$D/code/evaluate_round4_fit.py" --private /mnt/data/followup_private --out "$D" --fit "$D/private_artifacts/$id" --artifact-id "$id" > "$D/logs/eval_${id}.log" 2>&1 || echo "ERROR $id" >&2
  echo "EVALUATED $id"
done
