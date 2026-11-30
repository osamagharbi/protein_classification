#!/bin/bash
#SBATCH --job-name=HI_MAPS
#SBATCH --account=acu@v100
#SBATCH --constraint=v100-32g
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --hint=nomultithread
#SBATCH --time=10:00:00
#SBATCH --output=logs/interpret/%x_%A_%a.out
#SBATCH --error=logs/interpret/%x_%A_%a.err
# Array 0-2 = one seed each. Finished parts are skipped, so a timed-out task can simply be resubmitted.
set -euo pipefail
source "${PROJECT:-$WORK/hipatch_interpret}/interpret/jz/env.sh"
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then guard; fi   # if, not &&: a failed check must stop the job
set -- $RUNS; shift "$SLURM_ARRAY_TASK_ID"; RUN="$1"
S1="python -W ignore interpret/step1.py"; COMMON="--out $OUT --data-root $DATA --workers 8 $LIMIT"
python -W ignore interpret/tests/test_occlusion.py --run "$RUN" --data-root "$DATA" --n 6
$S1 verify --runs "$RUN" $COMMON
$S1 maps --run "$RUN" --split test $COMMON
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then $S1 maps --run "$RUN" --split test --random-init $COMMON; fi
$S1 maps --run "$RUN" --split train $COMMON
echo "MAPS DONE $RUN"
