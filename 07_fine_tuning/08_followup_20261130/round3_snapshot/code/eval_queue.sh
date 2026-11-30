#!/bin/bash
set -u
ROOT=$1; OUT=$2
for id in 15337909564 15338552955 15338538474 15338413079; do
  echo "$(date -u +%FT%TZ) START $id"
  python -u "$OUT/code/evaluate_runner_fit.py" --private "$ROOT" --out "$OUT" --fit "$OUT/private_artifacts/$id" --artifact-id "$id" > "$OUT/logs/svc_${id}_eval_console.log" 2>&1
  code=$?; echo "$(date -u +%FT%TZ) EXIT $id $code"
done
