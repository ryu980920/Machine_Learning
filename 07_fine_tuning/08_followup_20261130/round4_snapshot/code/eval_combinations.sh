#!/bin/bash
set -u
for id in 15339815595 15339615434 15339461122; do python -u /mnt/data/ft2_round4/code/evaluate_runner_fit.py --private /mnt/data/followup_private --out /mnt/data/ft2_round4 --fit /mnt/data/ft2_round4/private_artifacts/$id --artifact-id $id || echo "FAILED $id"; done
