#!/bin/bash
# ./interpret/jz/submit.sh smoke    8 surfaces per seed through step 1 (dev QoS, minutes) + the PDB download
# ./interpret/jz/submit.sh step1    full step 1
# ./interpret/jz/submit.sh step23   steps 2 and 3, after step 1 passed its gates
source "${PROJECT:-$WORK/hipatch_interpret}/interpret/jz/env.sh" >/dev/null 2>&1
set -euo pipefail
mkdir -p logs/interpret
for r in $RUNS; do [ -f "$r/best_model.pt" ] || { echo "missing checkpoint: $r"; exit 1; }; done
for d in ssl_graphs_1k_geom_enriched_ri_rot ssl_graphs_1k_geom_enriched_ri ssl_graphs_1k_patchassign_rot_k64 \
         ssl_graphs_1k_patchassign_rot_k16 ssl_graphs_1k_patchassign_rot_k256; do
  [ -d "$DATA/$d" ] || { echo "missing data folder: $DATA/$d"; exit 1; }; done
case "${1:-}" in
  smoke)
    F=$(sbatch --parsable interpret/jz/fetch.slurm)
    A=$(sbatch --parsable --array=0-2 --qos=qos_gpu-dev --time=01:00:00 --export=ALL,SMOKE=1 interpret/jz/step1_maps.slurm)
    B=$(sbatch --parsable --qos=qos_gpu-dev --time=00:30:00 --dependency=afterok:$A --export=ALL,SMOKE=1 interpret/jz/step1_report.slurm)
    echo "fetch=$F maps=$A report=$B" ;;
  step1)
    A=$(sbatch --parsable --array=0-2 --qos=qos_gpu-t3 interpret/jz/step1_maps.slurm)
    B=$(sbatch --parsable --qos=qos_gpu-t3 --dependency=afterok:$A interpret/jz/step1_report.slurm)
    echo "maps=$A report=$B" ;;
  step23)
    echo "steps 2-3 = $(sbatch --parsable --qos=qos_gpu-t3 interpret/jz/step23.slurm)" ;;
  *) echo "usage: submit.sh smoke|step1|step23"; exit 1 ;;
esac
