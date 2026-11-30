#!/bin/bash
#SBATCH --job-name=HI_FETCH
#SBATCH --account=acu@v100
#SBATCH --partition=prepost
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --hint=nomultithread
#SBATCH --time=06:00:00
#SBATCH --output=logs/interpret/%x_%j.out
#SBATCH --error=logs/interpret/%x_%j.err
# Public PDB data (prepost nodes have internet). Resumable: resubmit to continue.
set -euo pipefail
source "${PROJECT:-$WORK/hipatch_interpret}/interpret/jz/env.sh"
python interpret/fetch_pdb.py names entities select structures --out "$PDB"
echo "FETCH DONE"
