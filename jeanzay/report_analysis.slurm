#!/bin/bash
#SBATCH --job-name=REPORT_ANALYSIS
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:1
#SBATCH --hint=nomultithread
#SBATCH --qos=qos_gpu-dev
#SBATCH --account=acu@v100
#SBATCH --output=logs/fw/%x_%j.out
#SBATCH --error=logs/fw/%x_%j.err
#
# Numbers for the report's technical appendix (tools/report_analysis.py), from the finished
# fw studies in runs/fw_<study>/: per-seed statistics, Welch t-tests and learning curves, then
# SHREC2025 final-release per-class and error analysis from the rot25 checkpoints (inference
# only, 21 runs x 2,305 test surfaces). Writes runs/report_analysis/report_analysis.md.
#   mkdir -p logs/fw && sbatch jeanzay/report_analysis.slurm
set -euo pipefail

module purge
module load pytorch-gpu/py3/2.8.0
source "$WORK/myvenv/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" PYTHONUNBUFFERED=1

PROJECT="${PROJECT:-$WORK/protein_classification}"
OUT="${OUT:-$PROJECT/runs/report_analysis}"
cd "$PROJECT"

python -u tools/report_analysis.py seeds   --out "$OUT"
python -u tools/report_analysis.py classes --out "$OUT" --num-workers 8
python -u tools/report_analysis.py report  --out "$OUT"
echo "report analysis written to $OUT/report_analysis.md"
