#!/bin/bash
#SBATCH --job-name=MODELNET40_GPU
#SBATCH --time=01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --gres=gpu:1
#SBATCH --hint=nomultithread
#SBATCH --qos=qos_gpu-dev
#SBATCH --account=acu@v100
#SBATCH --output=logs/fw/%x_%j.out
#SBATCH --error=logs/fw/%x_%j.err
#
# jeanzay/build_modelnet40.slurm on a GPU dev node, for when the prepost queue is congested. The GPU is
# not used: the dev QoS just starts in minutes, and 10 workers build everything in about 20 min.
# Compute nodes have no internet, so the archive must already be in $SCRATCH/offmesh_src (download it
# with the 1-core prepost job, see the header of build_modelnet40.slurm):
#   FID=$(sbatch --parsable --cpus-per-task=1 --time=01:00:00 --export=ALL,ONLY_FETCH=1 jeanzay/build_modelnet40.slurm)
#   sbatch --dependency=afterok:$FID jeanzay/build_modelnet40_gpu.slurm
set -euo pipefail
ZIP="${SRC:-$SCRATCH/offmesh_src}/ModelNet40.zip"
if [ ! -f "$ZIP" ] || [ "$(stat -L -c %s "$ZIP")" != 2039180837 ]; then
  echo "!! $ZIP missing or incomplete; this node has no internet. Run the ONLY_FETCH=1 prepost job first."
  exit 1
fi
cd "${PROJECT:-$WORK/protein_classification}"
bash jeanzay/build_modelnet40.slurm
