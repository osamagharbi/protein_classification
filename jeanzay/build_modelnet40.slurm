#!/bin/bash
#SBATCH --job-name=MODELNET40
#SBATCH --account=acu@v100
#SBATCH --partition=prepost
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --hint=nomultithread
#SBATCH --time=01:30:00
#SBATCH --output=logs/fw/%x_%j.out
#SBATCH --error=logs/fw/%x_%j.err
#
# ModelNet40 for HiPatch: 12,311 CAD meshes, 40 classes, official split 9,843 train / 2,468 test.
# Downloads the official archive (modelnet.cs.princeton.edu, 2,039,180,837 bytes), checks that its
# split equals the committed data_labels/modelnet40/official, builds the graphs straight from the
# archive (no 9.8 GB extraction) and the k=64 geodesic patches:
#   $DATA_ROOT/offmesh_modelnet40  + offmesh_modelnet40_patchassign_k64
# Per mesh (prepare_off_hierarchy.py --dataset modelnet40): 10,000 uniform surface samples with face
# normals -> FPS 1,024 -> unit ball, kNN-16 graph, 16-channel HKS of that graph (exact eigensolver).
# CAD meshes are not manifold or watertight, so nothing is computed on the mesh surface itself.
#
#   mkdir -p logs/fw && sbatch jeanzay/build_modelnet40.slurm
# CPU job on prepost (internet access). Re-running is safe: finished graphs are skipped. A small request
# (8 cores, 1 h 30) starts much sooner on the shared prepost nodes than 32 cores; the build takes about
# 20 min with 8 workers. Login nodes cannot download it (the IDRIS proxy refuses the site). If prepost
# is congested, split the job: a 1-core download job here, then the build on a GPU dev node:
#   FID=$(sbatch --parsable --cpus-per-task=1 --time=01:00:00 --export=ALL,ONLY_FETCH=1 jeanzay/build_modelnet40.slurm)
#   sbatch --dependency=afterok:$FID jeanzay/build_modelnet40_gpu.slurm
set -euo pipefail

module purge
module load pytorch-gpu/py3/2.8.0
source "$WORK/myvenv/bin/activate"

PROJECT="${PROJECT:-$WORK/protein_classification}"
DATA_ROOT="${DATA_ROOT:-$SCRATCH/fw_data}"
SRC="${SRC:-$SCRATCH/offmesh_src}"
NW="${SLURM_CPUS_PER_TASK:-8}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one thread per worker process
cd "$PROJECT"
mkdir -p "$DATA_ROOT" "$SRC"

URL=https://modelnet.cs.princeton.edu/ModelNet40.zip
SIZE=2039180837
ZIP="$SRC/ModelNet40.zip"
OUT="$DATA_ROOT/offmesh_modelnet40"

echo "== 1/4 archive"
if [ ! -f "$ZIP" ] || [ "$(stat -L -c %s "$ZIP")" != "$SIZE" ]; then
  echo "  downloading $URL (2.0 GB)"
  wget -q -c -O "$ZIP" "$URL"
fi
[ "$(stat -L -c %s "$ZIP")" = "$SIZE" ] || { echo "!! ModelNet40.zip: wrong size"; exit 1; }
python - "$ZIP" <<'PY'
import sys, zipfile
bad = zipfile.ZipFile(sys.argv[1]).testzip()   # CRC of every member
sys.exit(f"!! corrupt member {bad}") if bad else print("  ok: every member passes its CRC check")
PY
if [ "${ONLY_FETCH:-0}" = "1" ]; then echo "ONLY_FETCH=1: archive ready in $ZIP"; exit 0; fi

echo "== 2/4 split: regenerate from the archive, must equal the committed one"
python -u tools/offmesh/modelnet40_split.py --zip "$ZIP"
git diff --quiet -- data_labels/modelnet40 \
  && echo "  VERIFIED: split files identical to the committed ones" \
  || { echo "!! split files differ from the committed ones (git diff data_labels/modelnet40)"; exit 1; }

echo "== 3/4 graphs and k=64 patches"
python -u prepare_off_hierarchy.py --dataset modelnet40 --input "$ZIP" --output "$OUT" --workers "$NW"
python -u tools/build_patchassign.py --input "$OUT" --out "${OUT}_patchassign_k64" --num-patches 64 --workers "$NW"

echo "== 4/4 checks"
python - "$OUT" <<'PY'
import csv, random, sys
from pathlib import Path
import torch
out = Path(sys.argv[1])
g = {p.stem for p in (out / "all").glob("*.pt")}
a = {p.stem for p in Path(f"{out}_patchassign_k64", "train_set").glob("*.pt")}
ids = {r["protein_id"] for f in Path("data_labels/modelnet40/official").glob("*.csv") for r in csv.DictReader(open(f))}
miss = ids - (g & a)
print(f"  {len(g)} graphs, {len(a)} patch files (expect 12311); split ids without both files: {len(miss)}")
sample = random.Random(0).sample(sorted(g), 1000)
comp = [torch.load(out / "all" / f"{s}.pt", map_location="cpu", weights_only=False)["meta"]["knn_components"]
        for s in sample]
print(f"  kNN-16 graph in more than one piece: {sum(c > 1 for c in comp) / 10:.1f}% of 1,000 random shapes "
      f"(max {max(comp)} pieces; patches handle this, unreachable points join the nearest seed)")
sys.exit(len(g) != 12311 or len(a) != 12311 or bool(miss))
PY
echo "ModelNet40 ready in $DATA_ROOT"
echo "next: STUDY=modelnet40 SEEDS=\"1 2 3\" SMOKE=1 ./jeanzay/submit_fw.sh   then the same without SMOKE=1"
