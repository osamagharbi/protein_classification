#!/bin/bash
#SBATCH --job-name=HI_STEP23
#SBATCH --account=acu@v100
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=10:00:00
#SBATCH --output=logs/interpret/%x_%j.out
#SBATCH --error=logs/interpret/%x_%j.err
# Step 2 (stops if the step 1 gates failed, unless FORCE=1) and step 3.
set -euo pipefail
source "${PROJECT:-$WORK/hipatch_interpret}/interpret/jz/env.sh"
export OMP_NUM_THREADS=10
N="python -W ignore"; C="--runs $RUNS --out $OUT --pdb $PDB --data-root $DATA"
$N interpret/step2.py dict $C ${FORCE:+--force}
for r in $RUNS; do $N interpret/step2.py delete --run "$r" $C; done
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
$N interpret/step2.py match $C --workers 10
$N interpret/step2.py report $C
$N interpret/step3.py map $C --unrotated "$DATA/ssl_graphs_1k_geom_enriched_ri" --workers 10
$N interpret/step3.py test $C --workers 10
$N interpret/step3.py report $C
mkdir -p runs/interpret && cp -r "$OUT/step2_report" "$OUT/step3_report" runs/interpret/
guard
echo "STEP23 DONE"
