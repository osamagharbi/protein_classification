# Sourced by every job of the study. Reads the core checkpoints and data; writes only under $ROOT and runs/interpret.
module purge
module load pytorch-gpu/py3/2.8.0
source "$WORK/myvenv/bin/activate"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PROJECT="${PROJECT:-$WORK/hipatch_interpret}"          # this clone, separate from the core checkout
CORE="${CORE:-$WORK/protein_classification}"           # core checkout: read only
ROOT="${ROOT:-$SCRATCH/hipatch_interpret}"
DATA="${DATA:-$SCRATCH/fw_data}"
OUT="$ROOT/out${SMOKE:+_smoke}"
PDB="$ROOT/pdb"
RUNS=""
for s in 1 2 3; do RUNS="$RUNS $CORE/runs/fw_rot25/runs/shrec25_enriched_k64_r25_inv_bidir_gvp_h256_s$s"; done
LIMIT="${SMOKE:+--limit 8}"
cd "$PROJECT"
mkdir -p "$OUT" "$PDB"
guard() {  # core code of this clone, core checkout, checkpoints
  python interpret/guard.py core
  python interpret/guard.py core --repo "$CORE"
  python interpret/guard.py runs --run-dirs $RUNS --record "$ROOT/checkpoints_sha256.json"
}
