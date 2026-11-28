# Future work on Jean-Zay: patch resolution, rotation invariance, multi-scale

Branch `future-work`. Everything runs from `$WORK/protein_classification`.
All new model options are opt-in: existing scripts, runs and checkpoints behave as before.

| Point | Question | Code | Compute |
|---|---|---|---|
| 2 | Do patch resolutions carry complementary information? Which patches carry the class signal? | `tools/ensemble_attribution.py` (existing checkpoints, inference only) | 1 GPU job, a few hours |
| 3 | Does an exactly rotation-invariant HiPatchNet hold its accuracy on rotated surfaces (FINAL SHREC2025 release)? | `--invariant`, `--test-rotations` | 60 runs |
| 4 | Does combining resolutions in one model help? | `--multi-assign-dirs`, `--fusion`, `--share-patch-gnn` | 40 runs (SHREC2019) + 20 (SHREC2025) |
| + | Does bidirectional message passing help? | `--use-bidirectional-edges` (existing flag) | 40 runs |
| 5 | All SHREC2025 experiments on the FINAL release itself (rotated train and test meshes, 98 classes) | `RELEASE=rot` graph build, study `rot25` | 1 CPU job + 10 arms x seeds |
| 6 | Does HiPatch work beyond proteins, on non-rigid shapes (SHREC2011, TOSCA)? | `jeanzay/build_offmesh.slurm`, studies `shrec11` and `tosca` | 1 CPU job + 2 x 5 arms |

## 0. Get the code

```bash
cd $WORK/protein_classification
git status                      # commit or stash any local edits first
git fetch origin && git checkout future-work && git pull
chmod +x jeanzay/*.sh
./jeanzay/restore_data.sh       # links or extracts every graph folder into $SCRATCH/fw_data
./jeanzay/check_data.sh         # confirms every input is present
```

About `restore_data.sh`:
- **What it does:** it looks in `$WORK`, `$SCRATCH` and `$STORE`. A graph folder that already exists is symlinked; one that exists only as an archive (`<name>.tar[.gz|.zst]`) is extracted. It reads the archive's layout first, so it does not matter how the archive was made.
- **Defaults:** once `$SCRATCH/fw_data` exists, every fw script uses it automatically, so `$WORK` inodes are not used. `DATA_ROOT=...` overrides this.
- **Scratch purge:** `$SCRATCH` deletes files not accessed for 30 days. If that happens, rerun the script; the archives stay in `$WORK`.
- **Missing data:** a dataset it cannot find is reported as `MISSING`. The planner also refuses to submit an arm whose data is missing, so submit only the arms you have, e.g. `ARMS="s19p_inv s19s_inv"`.

### SHREC2025 inputs: rebuild from the original archives

The paper's SHREC2025 folders (`ssl_graphs_1k_geom_enriched_ri`, `ssl_graphs_1k_patchassign_k64`) have been deleted from `$WORK`. One CPU job on `prepost` rebuilds them from the organisers' original, unrotated archives:

```bash
mkdir -p logs/fw && sbatch jeanzay/build_shrec25_graphs.slurm    # log: logs/fw/S25_GRAPHS_<jobid>.out
./jeanzay/check_data.sh                                            # when it finishes
```

What the job does:
1. **Archives:** it reuses `$WORK/datasets/train_set.tar.xz` if the size matches exactly (4,449,169,028 bytes), and otherwise downloads it. `test_set.tar.xz` (1.1 GB) is downloaded to `$SCRATCH/shrec25_orig/archives`.
2. **Graphs:** it runs the original pipeline unchanged (`tools/shrec25_rebuild/`, vendored copies of the original scripts) and uses the paper's split CSVs (`data_labels/shrec25_paper`).
3. **Patch files:** k = 64, 16 and 256, so `build_patchassign.slurm` is not needed for SHREC2025.
4. **Check against the paper graphs:** it compares a 100-graph sample with fingerprints of the paper graphs. Mesh edges and patch assignments must match exactly; floats must agree within 1e-4. **The job stops if anything differs.**
5. **Safety copies:** one tarball per folder in `$STORE/fw_archives/`. After a `$SCRATCH` purge, `restore_data.sh` extracts them again.

Re-running the job is safe: finished graphs are skipped.

**Tested locally:** the rebuild on 7 sampled meshes gave exactly the paper's graphs and k=64 patch files (largest float difference 0).

**Optional quick check first** (2 graphs, about 10 minutes; it catches dependency or download problems early):

```bash
ONLY=105m_1_A_A_model1,0 KS=64 SAVE=0 sbatch jeanzay/build_shrec25_graphs.slurm
```

The full run then continues from these 2 graphs.

## 1. Point 2: analysis of existing checkpoints

```bash
./jeanzay/extract_checkpoints.sh          # streams runs_20260907.tar.zst -> $SCRATCH/fw_ckpts (~5 min)
sbatch jeanzay/fw_analysis.slurm          # -> runs/fw_analysis/{shrec19_protein,shrec19_species,shrec25}/report.md
```

What the report contains:
- **Ensembles:** for each m, it compares m seeds of one resolution against m different resolutions (equal m).
  If cross-k beats the best same-k, the resolutions are complementary, which motivates point 4.
- **Patch attribution:** gradient × input on the final patch embeddings, which is exact for the max readout. Checks:
  - deletion curves (top vs random patches);
  - the fraction of patches that must be removed to flip the prediction;
  - correlation of importance with protrusion and with patch size;
  - cross-scale agreement of the importance maps.
  Per-node importance maps are saved for visualisation in `attribution/*_nodemaps.npz`.
- **Rotation test** of the current models: how much they lose when the test surfaces are rotated.
- **SHREC2025 re-scored** on the organisers' 28 Oct 2025 test labels (the papers used the original 2,311-surface labels).

## 2. Point 3: exact rotation invariance

```bash
SMOKE=1 STUDY=rotation ./jeanzay/submit_fw.sh     # 1 epoch per arm on the dev QoS: checks the whole chain
STUDY=rotation ./jeanzay/submit_fw.sh             # 6 arms x 10 seeds
python jeanzay/fw_grid.py --mode agg --study rotation   # -> runs/fw_rotation/summary.md
```

Arms:

| Arm | Data | Model |
|---|---|---|
| `s19p_inv`, `s19s_inv` | SHREC2019 protein / species | invariant HiPatchNet |
| `s25_inv` | SHREC2025, paper labels | invariant HiPatchNet |
| `s25final_base` | SHREC2025 FINAL labels (98 classes, 2,305 test) | current model |
| `s25final_so3` | SHREC2025 FINAL labels | current model + random-rotation augmentation |
| `s25final_inv` | SHREC2025 FINAL labels | invariant HiPatchNet |

Every run also reports its test metrics under 5 fixed random rotations (`F1w rotated`).

How the invariant model works:
- **Node input:** only invariant channels (potentials, the 6 geometric descriptors, distance to the centre).
- **Geometry:** coordinates enter only as relative geometry, and normals enter as GVP vectors.
- **Patches:** already invariant (FPS distances, geodesic Voronoi).
- **Check:** under rotation the logits change by about 1e-7, against up to 0.3 for the current model.

Why there are no rotated graphs: the FINAL release meshes are rotated copies of our surfaces. For the invariant model, the predictions are therefore the same on our graphs. The current models are scored on rotated versions through `--test-rotations`.

For an official submission to the organisers, build the graphs from the rotated meshes, which gives the same prediction for the invariant model.

## 3. Point 4: multi-scale model

```bash
STUDY=multiscale19 ./jeanzay/submit_fw.sh         # k = 16, 64, 256; gate fusion; shared vs separate patch GNN
python jeanzay/fw_grid.py --mode agg --study multiscale19

# SHREC2025: the k16 / k256 patch files come from build_shrec25_graphs.slurm (section 0)
STUDY=multiscale25 ./jeanzay/submit_fw.sh
```

Arm suffixes:
- `_shared`: one patch GNN for all resolutions, 0.69M parameters. The single-scale model trains 0.66M; its reported 0.76M includes a 99k SupCon head that is never used.
- `_sep`: one patch GNN per resolution, 1.22M parameters.
- `s25_k16`, `s25_k256` (multiscale25 only): single-resolution references. SHREC2025 otherwise only has k=64 runs.

### Is the multi-scale model implemented correctly?

`tools/verify_multiscale.py` answers this in two parts.

**Part 1, structure.** It runs on real graphs with untrained models and takes about a minute on the login node:

```bash
python tools/verify_multiscale.py --graph-dir $SCRATCH/fw_data/ssl_graphs_1k_geom_enriched_ri \
    --assign-dirs $SCRATCH/fw_data/ssl_graphs_1k_patchassign_k{16,64,256} --n 32
```

Each resolution must receive exactly the inputs of a single-scale run at that k. With one resolution, the model must give the single-scale model's logits; with three, each branch must equal a single-scale model, and the fused output must equal `head(sum_s gate_s * readout_s)`. The script also checks:
- gate weights: one per protein and resolution, summing to 1, independent of the rest of the batch;
- gradients reach the gate and every branch;
- rotation invariance, with `--invariant`;
- bidirectional edges.

All 31 checks pass on local data.

**Part 2, trained runs** (test set, a few minutes on one GPU):

```bash
srun --account=acu@v100 --qos=qos_gpu-dev --gres=gpu:1 --cpus-per-task=10 --hint=nomultithread --time=00:30:00 \
    python tools/verify_multiscale.py --skip-structure --runs-root runs/fw_multiscale25/runs --data-root $SCRATCH/fw_data
```

For each run it reports:
- accuracy with the learned gate, with each resolution alone, without each resolution, and with equal weights;
- gate statistics: mean weight per resolution, entropy, and the classes per resolution.

The report goes to `runs/fw_analysis/multiscale_check/report.md`. How to read it:
- **Gate collapse:** one resolution alone ≈ the full model, with low entropy, means the model is single-scale in practice.
- **Gate not helping:** equal weights ≈ the learned gate means the gate adds nothing.

Compare against the single-scale k64 recheck runs (same seeds 1–10).
To see which resolution each class relies on (gate weights per class), run:

```bash
python tools/ensemble_attribution.py --runs-root runs/fw_multiscale19/runs --include . \
    --stages predict report --out runs/fw_analysis/multiscale19
```

## 4. Bidirectional message passing

The reported models pass messages along each stored edge in one direction only. `edge_index_mesh` stores every undirected edge once, from the lower to the higher node index. As a result, 9.4% (SHREC2019) and 24.3% (SHREC2025) of nodes receive no neighbour message.

```bash
STUDY=edges ./jeanzay/submit_fw.sh     # s19p/s19s/s25 reference + bidirectional edges, and invariant FINAL + bidirectional
python jeanzay/fw_grid.py --mode agg --study edges
```

## 5. SHREC2025 FINAL release (rotated meshes): every experiment again

Sections 2–4 train on our graphs of the original, unrotated surfaces. The `s25final_*` arms only change the labels and rotate the *test* set. In the FINAL release, the *training* meshes are rotated as well, each surface by its own random rotation. Study `rot25` reruns every SHREC2025 experiment on graphs built from the released rotated meshes: the official protocol.

**Inputs.** The rotated archives are already on Jean-Zay: the Mamba baselines downloaded them to `$SCRATCH/shrec25_final_rot/raw/archives/`, and the job reuses them without downloading again. One CPU job builds `ssl_graphs_1k_geom_enriched_ri_rot` (9,219 train / 2,305 test, 98 classes) and `ssl_graphs_1k_patchassign_rot_k{64,16,256}` under `$SCRATCH/fw_data`:

```bash
mkdir -p logs/fw && RELEASE=rot sbatch jeanzay/build_shrec25_graphs.slurm
grep -E "streaming|built|compared|overlap|resid|patches:|VERIFIED|FAIL|ready" logs/fw/S25_GRAPHS_<jobid>.out
```

The job checks every rotated graph against the paper graph of the same id (`tools/shrec25_rebuild/compare_rotated.py`; the paper graphs must be in `$SCRATCH/fw_data`). It matches vertices by rotation-invariant keys (the two potentials and the distance to the centre) and requires three things:
- at least 20 shared vertices;
- one rotation mapping the shared vertices onto each other, with residual at most 1e-4;
- **coverage:** FPS guarantees that every mesh vertex lies within the last sampling gap of the sample. So every rotated vertex, turned back, must lie within that gap of a paper vertex, and vice versa. Coverage is the ratio of that distance to the gap and must be at most 1.05. A different surface breaks this.

It also reports where the two sampling paths split, the mesh-edge agreement and, for k=64, the patch count and adjusted Rand index (ARI) of the patches. Per-graph results go to `ssl_graphs_1k_geom_enriched_ri_rot/checks/`.

Why the vertex sets differ at all: FPS computes distances in float32 as |a|^2 - 2a.b + |b|^2, which is not exact under rotation. A near-tie can flip at some pick, and every later pick then follows another, equally valid path over the same surface. The sampler largely comes back to the same vertices, so the shared vertices are spread over the whole sequence: the 5 lowest-overlap graphs split as early as picks 1–25 and still share 395–901 of 1000 vertices.

Result of the build (job 906399):
- **Vertices:** 95.7% of the 11,524 graphs share every vertex, and 99% share at least 99.6%. Only 4 share less than 90% (the lowest, 8ysx, 395 of 1000).
- **Same surfaces:** every graph fits one rotation (residual at most 4.6e-5) with coverage at most 1.000.
- **Patches (k=64):** identical (ARI 1) in 97.9% of graphs, including every graph that shares all its vertices. The minimum ARI is 0.43, in graphs whose sampling split early, because `build_patchassign.py` picks its first seed by node index.

A local check on 7 surfaces (4 compared in full, 3 through the job itself) gave these results:
- **Same surfaces:** the same 1,000 sampled vertices and the same mesh edges.
- **A pure rotation:** xyz and normals differ by a rotation, with residual about 1e-7 and angles of 125–176°.
- **Same patches:** the k=64 partitions of the 4 surfaces compared in full are identical (adjusted Rand index 1.000).
- **Node order:** about 1% of nodes swap position, from float32 near-ties in FPS, so exact hashes cannot match. Edge directions are unchanged.

**Arms** (`jeanzay/fw_grid.py`; same recipe, final labels, 5 extra test rotations for single-scale arms):

| Arm | Question |
|---|---|
| `r25_k64` | reference HiPatchNet, k=64, under the official protocol |
| `r25_so3` | + random-rotation augmentation |
| `r25_inv` | exactly rotation-invariant encoder |
| `r25_bidir`, `r25_inv_bidir` | bidirectional message passing, alone and with the invariant encoder |
| `r25_k16`, `r25_k256` | patch resolution |
| `r25_ms_gate_shared`, `r25_ms_gate_sep` | gated multi-scale k = 16/64/256 |
| `r25_flat5` | no patch stage (5 node layers): does the hierarchy still help? |

```bash
SMOKE=1 STUDY=rot25 ./jeanzay/submit_fw.sh                                     # 1 epoch per arm (10 tasks, dev QoS)
QOS=qos_gpu-t3 TIME=02:00:00 SEEDS="1 2 3" STUDY=rot25 ./jeanzay/submit_fw.sh   # 30 runs, ~30-45 min each
python jeanzay/fw_grid.py --mode agg --study rot25 --seeds 1 2 3                # -> runs/fw_rot25/summary.md
```

The analyses work the same way on these runs:

```bash
python tools/ensemble_attribution.py --runs-root runs/fw_rot25/runs --include "r25_k" \
    --stages predict ensemble report --ensemble-size 3 --out runs/fw_analysis/rot25_ensembles
python tools/verify_multiscale.py --skip-structure --runs-root runs/fw_rot25/runs --data-root $SCRATCH/fw_data \
    --out runs/fw_analysis/rot25_multiscale_check/report.md
```

## Notes

- **Override variables:** `SEEDS="1 2"`, `ARMS="s25final_inv"`, `CONCURRENCY=20`, `DATA_ROOT=...`, `DRY_RUN=1`.
- **Outputs:** in `runs/fw_<study>/runs/<run>/`, three files per run.
- **Run names:** they encode the arm and seed. Finished runs are skipped on resubmission.
- **Seeds:** 1–10, matching `runs/shrec19_recheck` and `runs/shrec_crosseval`, so comparisons with the single-scale reference are paired.
- **SHREC2025 labels:** `data_labels/` holds the FINAL-release and 28 Oct 2025 label sets in our graph ID format. They were built by `tools/make_shrec25_label_sets.py`.


## 6. Non-protein meshes: SHREC2011 non-rigid and TOSCA

Do the patch model and its node-level fixes carry over to generic shapes? Both datasets contain the same objects in many poses (people, animals, hands), so xyz coordinates change with pose while the heat-kernel signature (HKS) barely does.

| Dataset | Meshes | Classes | Split (no official one exists) |
| --- | --- | --- | --- |
| SHREC2011 non-rigid watertight | 600 | 30 × 20 | `split10`: 10 train / 10 test per class, 3 random draws (seed = draw); 2 of the 10 training meshes per class validate |
| TOSCA | 80 | 9 (3 to 20 each) | stratified 4-fold cross-validation (seed = fold); 1 training mesh per class validates |

The split files are committed in `data_labels/shrec11` and `data_labels/tosca` (`tools/offmesh/make_splits.py`).

**Data.** One CPU job (about 5 minutes) downloads the official archives (NIST for SHREC2011, the CorrsBlended package for TOSCA), extracts them, regenerates the split files from the official SHREC2011 class file (stops if they differ from the committed ones), converts every mesh with `prepare_off_hierarchy.py` (1,024 vertices by FPS, kNN-16 edges, xyz + normals + 16-channel HKS) and builds k = 64 patches:

```bash
mkdir -p logs/fw && sbatch jeanzay/build_offmesh.slurm
```

**Arms** (same recipe as the other studies, bidirectional edges, 5 test rotations; 300 epochs, patience 60, batch 32 because the training sets are small):

| Arm | Features | What it tests |
| --- | --- | --- |
| `s11_xyz` / `tos_xyz` | xyz | the SHREC2019 setting: coordinates only |
| `*_xyz_so3` | xyz + rotation augmentation | does augmentation fix orientation? |
| `*_hks_xyz` | xyz + HKS | intrinsic features added |
| `*_inv_hks` | normals + HKS, `--invariant` | exactly rotation-invariant, intrinsic |
| `*_inv_hks_flat5` | as above, no patches | does the patch stage help here? |

```bash
SMOKE=1 STUDY=shrec11 ./jeanzay/submit_fw.sh
QOS=qos_gpu-t3 TIME=01:00:00 SEEDS="1 2 3" STUDY=shrec11 ./jeanzay/submit_fw.sh
QOS=qos_gpu-t3 TIME=01:00:00 SEEDS="1 2 3 4" STUDY=tosca ./jeanzay/submit_fw.sh
python jeanzay/fw_grid.py --mode agg --study shrec11 --seeds 1 2 3
python jeanzay/fw_grid.py --mode agg --study tosca --seeds 1 2 3 4
```

**Tested locally:** the build job end to end (600 + 80 meshes, all checks pass, 78 s on 8 cores); 1-epoch runs of three arms; one full TOSCA run (`tos_inv_hks`, fold 1): accuracy 0.545, identical under rotation, 1.6 min. Earlier local single runs with a GIN encoder scored 0.74 (SHREC2011, HKS) and 0.25 to 0.50 (TOSCA).

**First results (Jean-Zay, accuracy, mean ± std).** SHREC2011 (3 draws): `inv_hks` 0.839 ± 0.018 > `inv_hks_flat5` 0.801 > `hks_xyz` 0.768 > `xyz` 0.418 ± 0.259 > `xyz_so3` 0.038 (chance). TOSCA (4 folds): `inv_hks` 0.559 ± 0.092 > `inv_hks_flat5` 0.425 > `hks_xyz` 0.416 > `xyz` 0.366 > `xyz_so3` 0.263 (= always predicting the largest class). The ranking matches SHREC2025, but published SHREC2011 split10 results are near 99 %.

### 6b. Surface build: HKS and edges from the mesh, not from the 3D kNN graph

**Why.** The first build computes the HKS and the patches on the kNN-16 graph of the 1,024 sampled points. When limbs touch, 3D neighbours jump across the gap, so the features change with the pose. Measured on the same 1,024 vertices in two poses of TOSCA michael: the kNN HKS correlates only 0.73 to 0.91 and 23 % of the edges change; the surface HKS correlates 0.99 to 1.00.

**What `--topology surface` does** (`prepare_off_hierarchy.py`): HKS from the cotangent Laplace-Beltrami operator of the full mesh (scaled to unit area, 128 eigenpairs, 16 fixed times, divided by the heat trace, log; no per-mesh standardisation), read at the sampled vertices; `edge_index_mesh` = adjacency of the samples' geodesic Voronoi cells on the full mesh (about 6 neighbours, used by the patch builder); `edge_index` = its 2-ring (about 19 neighbours, used for message passing with `--use-bidirectional-edges`). Sampling, xyz and normals are unchanged.

**Untrained HKS baseline** (`tools/offmesh/hks_baseline.py`; per-channel 16-bin histogram + mean + std of the stored HKS, trained on train + val = the standard 10 per class; runs at the end of the build job):

| Dataset | Build | 1-NN, L1 | Logistic regression |
| --- | --- | --- | --- |
| SHREC2011 | kNN (Jean-Zay / local) | 0.741 ± 0.005 / 0.793 ± 0.018 | 0.708 ± 0.021 / 0.787 ± 0.017 |
| SHREC2011 | surface | **0.996 ± 0.005** | 0.993 ± 0.006 |
| TOSCA | kNN (Jean-Zay / local) | 0.415 ± 0.050 / 0.605 ± 0.096 | 0.470 ± 0.117 / 0.664 ± 0.045 |
| TOSCA | surface | **1.000 ± 0** | **1.000 ± 0** |

The surface numbers are identical on Jean-Zay (job 937161) and locally. The kNN numbers are not: the kNN HKS asks ARPACK for the smallest eigenvalues directly (`which="SM"`, tol 1e-3), which converges loosely and depends on the BLAS and the random start vector, so the old features were also machine-dependent noise (the surface HKS uses shift-invert, tol 1e-8). The kNN baseline is close to the trained network on the kNN build (Jean-Zay 0.741 vs 0.839 on SHREC2011), so the input features, not the model, were the limit. With surface HKS both benchmarks are nearly solved by the features alone. A trained model must therefore at least match the baseline to be worth reporting.

```bash
TOPOLOGY=surface sbatch jeanzay/build_offmesh.slurm      # about 10 min on prepost; prints the baseline table
SMOKE=1 STUDY=tosca_surf ./jeanzay/submit_fw.sh
QOS=qos_gpu-t3 TIME=01:00:00 SEEDS="1 2 3" STUDY=shrec11_surf ./jeanzay/submit_fw.sh
QOS=qos_gpu-t3 TIME=01:00:00 SEEDS="1 2 3 4" STUDY=tosca_surf ./jeanzay/submit_fw.sh
python jeanzay/fw_grid.py --mode agg --study shrec11_surf --seeds 1 2 3
python jeanzay/fw_grid.py --mode agg --study tosca_surf --seeds 1 2 3 4
```

Studies `shrec11_surf` / `tosca_surf`: arms `xyz`, `hks_xyz`, `inv_hks`, `inv_hks_flat5` on the surface build (`xyz_so3` dropped: chance on both datasets). Tested locally: the build job end to end with `TOPOLOGY=surface` (all checks pass), and a 1-epoch `toss_inv_hks` run.

**Surface-build results (Jean-Zay, accuracy, mean ± std; untrained baseline 0.996 / 1.000).**

| Arm | SHREC2011 (3 draws) | TOSCA (4 folds) | mAP SHREC2011 / TOSCA | Rotated |
| --- | --- | --- | --- | --- |
| `inv_hks` | 0.987 ± 0.010 | **0.913 ± 0.040** | **0.999** / **0.973** | identical |
| `inv_hks_flat5` | **0.988 ± 0.006** | 0.897 ± 0.046 | 0.996 / 0.910 | identical |
| `hks_xyz` | 0.986 ± 0.007 | 0.758 ± 0.089 | 0.998 / 0.859 | 0.950 / 0.640 |
| `xyz` | 0.397 ± 0.265 | 0.358 ± 0.110 | 0.441 / 0.491 | 0.101 / 0.181 |

Surface features lift `inv_hks` from 0.839 to 0.987 (SHREC2011) and from 0.559 to 0.913 (TOSCA). The network stays below the untrained baseline, which also trains on 10 meshes per class instead of 8 (+ 2 for validation). Patches tie on accuracy and give a higher mAP on both datasets.

**Standard protocol** (studies `shrec11_std`, `tosca_std`; arms `*_hks_xyz_std`, `*_inv_hks_std`, `*_inv_hks_flat5_std`). The published split10 numbers train on all 10 meshes per class with no validation set. `--no-val` merges the val CSV into training, trains a fixed 300 epochs with the cosine schedule and tests the final model (no model selection, no early stopping). Same draws and folds as above, so each run pairs with its validated counterpart. Tested locally: `toss_inv_hks_std`, fold 1, 300 epochs (4.4 min), accuracy 0.955, identical under rotation.

```bash
SMOKE=1 STUDY=tosca_std ./jeanzay/submit_fw.sh
QOS=qos_gpu-t3 TIME=01:00:00 SEEDS="1 2 3" STUDY=shrec11_std ./jeanzay/submit_fw.sh
QOS=qos_gpu-t3 TIME=01:00:00 SEEDS="1 2 3 4" STUDY=tosca_std ./jeanzay/submit_fw.sh
python jeanzay/fw_grid.py --mode agg --study shrec11_std --seeds 1 2 3
python jeanzay/fw_grid.py --mode agg --study tosca_std --seeds 1 2 3 4
```

**Standard-protocol results (Jean-Zay, accuracy, mean ± std; untrained baseline 0.996 / 1.000).**

| Arm | SHREC2011 (3 draws) | TOSCA (4 folds) | Rotated SHREC2011 / TOSCA | Validated protocol, for comparison |
| --- | --- | --- | --- | --- |
| `inv_hks_flat5_std` | **0.997 ± 0.003** | **0.988 ± 0.021** | identical | 0.988 / 0.897 |
| `inv_hks_std` | 0.993 ± 0.005 | 0.975 ± 0.043 | identical | 0.987 / 0.913 |
| `hks_xyz_std` | 0.994 ± 0.003 | 0.889 ± 0.061 | 0.993 / 0.796 | 0.986 / 0.758 |

Training on all 10 meshes per class with a fixed budget closes the gap to the untrained baseline: SHREC2011 0.993 to 0.997 (1 to 2 errors in 300 test meshes), in line with the published split10 results. On TOSCA, the validated protocol lost 6 to 9 points to its 9-mesh validation set. Patches give no gain on these benchmarks (the flat model is 0.3 and 1.3 points higher, within noise): both are close to solved by surface HKS alone, so they cannot separate architectures.

## 7. ModelNet40: rigid CAD shapes, 40 classes

SHREC2011 and TOSCA are saturated (section 6), so they cannot separate architectures. ModelNet40 is the standard point-cloud benchmark: 12,311 CAD meshes, 40 classes, official split 9,843 train / 2,468 test, a 10-to-1 class imbalance, and published results for most point-cloud models.

**Data.** `jeanzay/build_modelnet40.slurm` (prepost, 8 cores, about 20 min plus the download) fetches the official archive (`https://modelnet.cs.princeton.edu/ModelNet40.zip`, 2,039,180,837 bytes), checks every member's CRC, regenerates the split and stops unless it equals the committed `data_labels/modelnet40/official` (written by `tools/offmesh/modelnet40_split.py`; identical to PointNet++'s `modelnet40_train.txt` / `modelnet40_test.txt`, same alphabetical class ids). Graphs are built straight from the archive (`prepare_off_hierarchy.py --dataset modelnet40`), then the k = 64 patches:

* 10,000 points sampled uniformly over the mesh area, each with its face normal (the recipe of PointNet++'s `modelnet40_normal_resampled`), then FPS to 1,024 points, unit ball;
* kNN-16 graph in 3D. CAD meshes are not manifold or watertight and many have a few dozen vertices, so nothing is computed on the mesh surface itself;
* 16-channel HKS of the kNN graph, the same definition as the first SHREC2011/TOSCA build but with a dense LAPACK eigensolver (exact and machine-independent; ARPACK at tol 1e-3 was not, section 6b) and every zero mode dropped when the kNN graph falls into pieces.

Fixes in the shared code: the OFF reader accepts the ModelNet40 header quirk (`OFF1484 1116 0` on one line; 2 of 13 sampled meshes have it) and parses with numpy (largest mesh 173 MB); it gives identical meshes on SHREC2011 and TOSCA. Built locally on 13 real ModelNet40 meshes (0.3 s each, kNN graph connected for all).

**Protocol.** Shapes are upright-aligned, so the standard protocol trains without rotations: `--augment --aug-rotation none` (scale ±10 % and jitter only; `--aug-rotation` is new, default `so3` keeps the old behaviour). There is no validation file: `--no-val`, the FIXED recipe (150 epochs, cosine), final model tested, as most papers train on the full training set. Bidirectional edges. Every run is also tested under 5 random rotations. Metrics: overall accuracy (`acc`) and mean class accuracy (`bal. acc (present)` in the agg table, the papers' mAcc).

| Arm | Features | Model | Compare with |
| --- | --- | --- | --- |
| `mn_xyz` | xyz + normals | plain | point-cloud models, aligned protocol |
| `mn_xyz_flat5` | xyz + normals | no patch stage, 5 node layers | `mn_xyz`: do patches help? |
| `mn_inv_hks` | HKS + normals, invariant | exactly rotation-invariant | rotation-invariant models (any train/test rotation) |
| `mn_inv_hks_flat5` | same | invariant, no patch stage | `mn_inv_hks` |

```bash
mkdir -p logs/fw && sbatch jeanzay/build_modelnet40.slurm
# if prepost is congested instead: 1-core download job on prepost, then the build on a GPU dev node
# FID=$(sbatch --parsable --cpus-per-task=1 --time=01:00:00 --export=ALL,ONLY_FETCH=1 jeanzay/build_modelnet40.slurm)
# sbatch --dependency=afterok:$FID jeanzay/build_modelnet40_gpu.slurm
SMOKE=1 SEEDS="1" STUDY=modelnet40 ./jeanzay/submit_fw.sh
QOS=qos_gpu-t3 TIME=04:00:00 SEEDS="1 2 3" STUDY=modelnet40 ./jeanzay/submit_fw.sh
python jeanzay/fw_grid.py --mode agg --study modelnet40 --seeds 1 2 3
```

12 runs; at the SHREC2025 speed (same 1,024-point graphs, similar training-set size) about 45 min each. Tested locally: the builder on a fake archive with the real layout and on 13 real meshes, the patch builder, and 1-epoch runs of `mn_xyz` and `mn_inv_hks_flat5` (no validation file, no rotation in augmentation, the invariant arm identical under rotation).
