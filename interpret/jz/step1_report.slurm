#!/bin/bash
#SBATCH --job-name=HI_STEP1
#SBATCH --account=acu@v100
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=08:00:00
#SBATCH --output=logs/interpret/%x_%j.out
#SBATCH --error=logs/interpret/%x_%j.err
# Deletion / insertion curves of the three seeds, then the report with the gates.
set -euo pipefail
source "${PROJECT:-$WORK/hipatch_interpret}/interpret/jz/env.sh"
S1="python -W ignore interpret/step1.py"; COMMON="--out $OUT --data-root $DATA --workers 8 $LIMIT"
for r in $RUNS; do $S1 curves --run "$r" --runs $RUNS $COMMON; done
$S1 report --runs $RUNS --out "$OUT" --test-meta "$PDB/test_names.csv" --entities "$PDB/entities.json"
mkdir -p runs/interpret && cp -r "$OUT/step1_report" "runs/interpret/step1${SMOKE:+_smoke}"
guard
echo "STEP1 DONE"
