#!/usr/bin/env python3
"""Future-work training launcher for Jean-Zay Slurm arrays (points 3 and 4).

One array task = one (arm, seed) = one single-GPU training of
classify_hierarchical_gnn.py with the paper's FIXED recipe (grid_hiergin.FIXED:
3 node + 2 patch layers, attention pooling, max readout, label smoothing 0.1,
cosine LR, 150 epochs, patience 30), HiPatchNet (gvp) node encoder, hidden 256.

Studies
  rotation      point 3: exactly rotation-invariant HiPatchNet (--invariant), every
                run also evaluated under 5 fixed random rotations (--test-rotations 5).
                On the SHREC2025 FINAL labels (rotated release) three arms are paired:
                original model / original + SO(3) augmentation / invariant.
  multiscale19  point 4: multi-scale model (k = 16, 64, 256 on one shared encoder),
                gate fusion, shared (param-matched) vs separate patch GNNs, SHREC2019.
  multiscale25  same on SHREC2025 (needs k16/k256 sidecars: jeanzay/build_patchassign.slurm).
  edges         reference model with bidirectional message passing (the reported models
                use each stored edge in one direction only), + the invariant FINAL arm.
  rot25         every SHREC2025 experiment again on the FINAL release itself: graphs built
                from the organisers' ROTATED meshes (train AND test rotated, 98 classes;
                jeanzay/build_shrec25_graphs.slurm with RELEASE=rot): reference, SO(3) aug,
                invariant, bidirectional, invariant+bidirectional, k = 16/64/256, gated
                multi-scale (shared / separate), flat (no patch stage).

Modes
  plan  print the task list and TASKS=<n> (read by submit_fw.sh)
  run   run task --task-id
  agg   collect every finished run of a study into summary.md / summary.csv

Seeds 1-10 match the clean recheck runs (runs/shrec19_recheck), so single-scale
baselines are paired by seed with existing results.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from grid_hiergin import FIXED, DATASETS, TRAIN, resolve_paths  # noqa: E402

LABELS = REPO / "data_labels"
# FINAL release graphs, built from the rotated meshes (RELEASE=rot sbatch jeanzay/build_shrec25_graphs.slurm)
ROT_GRAPHS = "ssl_graphs_1k_geom_enriched_ri_rot"
ROT_ASSIGN = "ssl_graphs_1k_patchassign_rot_k{k}"
ROT = ["--test-rotations", "5"]
SO3_AUG = ["--augment", "--aug-scale-std", "0", "--aug-jitter-std", "0"]
# Non-protein OFF meshes (jeanzay/build_offmesh.slurm -> $DATA_ROOT/offmesh_<ds>, 1,024 vertices, kNN-16,
# xyz + normals + 16-channel HKS). No official classification split: seed s = split s (SHREC2011
# 'split10' draw s) or fold s (TOSCA 4-fold CV), files in data_labels/ (tools/offmesh/make_splits.py).
OFF = {
    "shrec11": dict(graphs="offmesh_shrec11", split="shrec11/split10_seed{seed}"),
    "tosca":   dict(graphs="offmesh_tosca",   split="tosca/cv4_fold{seed}"),
    # --topology surface: HKS and edges from the mesh surface instead of the 3D kNN graph
    # (pose-invariant; the kNN HKS correlates only 0.73-0.91 between two poses of TOSCA michael)
    "shrec11_surf": dict(graphs="offmesh_shrec11_surf", split="shrec11/split10_seed{seed}"),
    "tosca_surf":   dict(graphs="offmesh_tosca_surf",   split="tosca/cv4_fold{seed}"),
    # ModelNet40 (jeanzay/build_modelnet40.slurm): 12,311 CAD meshes, 40 classes, official 9,843 / 2,468
    # split, no validation file (train on all of it, fixed epochs: --no-val). Point-cloud recipe:
    # 10,000 uniform surface samples with normals -> FPS 1,024, kNN-16, exact kNN-graph HKS.
    "modelnet40":   dict(graphs="offmesh_modelnet40", split="modelnet40/official", val=False,
                         build="sbatch jeanzay/build_modelnet40.slurm"),
}
BIDIR = ["--use-bidirectional-edges"]
OFF_RECIPE = ["--epochs", "300", "--patience", "60", "--batch-size", "32"]   # 49-240 training meshes
# ModelNet40: the FIXED recipe (150 epochs, cosine), final model tested, every seed on the same split.
# Shapes are upright-aligned, so the standard protocol trains without rotations: scale +-10 % and
# jitter only. The rotation test (ROT) shows what each model gives on arbitrarily rotated shapes.
MN = BIDIR + ROT + ["--augment", "--aug-rotation", "none", "--no-val"]

ARMS = {
    # ---------------- point 3: rotation invariance ----------------
    "s19p_inv":        dict(ds="shrec19_protein", fg="geom", k=64, flags=["--invariant"] + ROT),
    "s19s_inv":        dict(ds="shrec19_species", fg="geom", k=64, flags=["--invariant"] + ROT),
    "s25_inv":         dict(ds="shrec25", fg="enriched", k=64, flags=["--invariant"] + ROT),
    "s25final_base":   dict(ds="shrec25", fg="enriched", k=64, labels="final", flags=ROT),
    "s25final_so3":    dict(ds="shrec25", fg="enriched", k=64, labels="final", flags=SO3_AUG + ROT),
    "s25final_inv":    dict(ds="shrec25", fg="enriched", k=64, labels="final", flags=["--invariant"] + ROT),
    # ---------------- message-passing direction (found 2026-11-26) ----------------
    # The reported models pass messages along each stored edge in ONE direction
    # (edge_index_mesh stores every undirected edge once, low -> high node index):
    # 9.4% (SHREC2019) / 24.3% (SHREC2025) of nodes get no neighbour message.
    # These arms rerun the reference with both directions (--use-bidirectional-edges).
    "s19p_bidir":        dict(ds="shrec19_protein", fg="geom", k=64, flags=["--use-bidirectional-edges"]),
    "s19s_bidir":        dict(ds="shrec19_species", fg="geom", k=64, flags=["--use-bidirectional-edges"]),
    "s25_bidir":         dict(ds="shrec25", fg="enriched", k=64, flags=["--use-bidirectional-edges"]),
    "s25final_inv_bidir": dict(ds="shrec25", fg="enriched", k=64, labels="final",
                               flags=["--invariant", "--use-bidirectional-edges"] + ROT),
    # invariant + bidirectional on the PAPER labels: directly comparable with the HiPatch reference
    "s25_inv_bidir":     dict(ds="shrec25", fg="enriched", k=64,
                              flags=["--invariant", "--use-bidirectional-edges"] + ROT),
    # ---------------- point 4: multi-scale ----------------
    "ms19p_gate_shared": dict(ds="shrec19_protein", fg="geom", ks=[16, 64, 256],
                              flags=["--fusion", "gate", "--share-patch-gnn"]),
    "ms19p_gate_sep":    dict(ds="shrec19_protein", fg="geom", ks=[16, 64, 256], flags=["--fusion", "gate"]),
    "ms19s_gate_shared": dict(ds="shrec19_species", fg="geom", ks=[16, 64, 256],
                              flags=["--fusion", "gate", "--share-patch-gnn"]),
    "ms19s_gate_sep":    dict(ds="shrec19_species", fg="geom", ks=[16, 64, 256], flags=["--fusion", "gate"]),
    "ms25_gate_shared":  dict(ds="shrec25", fg="enriched", ks=[16, 64, 256],
                              flags=["--fusion", "gate", "--share-patch-gnn"]),
    "ms25_gate_sep":     dict(ds="shrec25", fg="enriched", ks=[16, 64, 256], flags=["--fusion", "gate"]),
    # single-resolution references for the multi-scale arms, same paper labels and pipeline
    "s25_k64":           dict(ds="shrec25", fg="enriched", k=64, flags=[]),
    "s25_k16":           dict(ds="shrec25", fg="enriched", k=16, flags=[]),
    "s25_k256":          dict(ds="shrec25", fg="enriched", k=256, flags=[]),
    # ---------------- FINAL release, rotated meshes (train and test), 98 classes ----------------
    # same recipe; every single-scale arm is also scored under 5 extra random rotations (ROT)
    "r25_k64":           dict(ds="shrec25", fg="enriched", k=64, release="rot", flags=ROT),
    "r25_so3":           dict(ds="shrec25", fg="enriched", k=64, release="rot", flags=SO3_AUG + ROT),
    "r25_inv":           dict(ds="shrec25", fg="enriched", k=64, release="rot", flags=["--invariant"] + ROT),
    "r25_bidir":         dict(ds="shrec25", fg="enriched", k=64, release="rot",
                              flags=["--use-bidirectional-edges"] + ROT),
    "r25_inv_bidir":     dict(ds="shrec25", fg="enriched", k=64, release="rot",
                              flags=["--invariant", "--use-bidirectional-edges"] + ROT),
    "r25_k16":           dict(ds="shrec25", fg="enriched", k=16, release="rot", flags=ROT),
    "r25_k256":          dict(ds="shrec25", fg="enriched", k=256, release="rot", flags=ROT),
    "r25_ms_gate_shared": dict(ds="shrec25", fg="enriched", ks=[16, 64, 256], release="rot",
                               flags=["--fusion", "gate", "--share-patch-gnn"]),
    "r25_ms_gate_sep":   dict(ds="shrec25", fg="enriched", ks=[16, 64, 256], release="rot",
                              flags=["--fusion", "gate"]),
    "r25_flat5":         dict(ds="shrec25", fg="enriched", k=64, release="rot",   # no patch stage, 5 node layers
                              flags=["--flat", "--node-layers", "5"] + ROT),
    # multi-scale with the other two fusions, on top of the best node-level setting (invariant +
    # bidirectional edges); compare with r25_inv_bidir. concat = per-feature weighting of the scales,
    # mean = the learned version of the cross-k ensemble (which lost to same-k seeds by 0.006)
    "r25_ms_concat_inv_bidir": dict(ds="shrec25", fg="enriched", ks=[16, 64, 256], release="rot",
                                    flags=["--fusion", "concat", "--invariant", "--use-bidirectional-edges"] + ROT),
    "r25_ms_mean_inv_bidir":   dict(ds="shrec25", fg="enriched", ks=[16, 64, 256], release="rot",
                                    flags=["--fusion", "mean", "--invariant", "--use-bidirectional-edges"] + ROT),
    # ---------------- non-protein meshes: SHREC2011 non-rigid (30 classes), TOSCA (9 classes) ----------------
    # xyz alone (as on SHREC2019) vs xyz + augmentation vs HKS: which survives pose changes?
    **{f"{p}_{name}": dict(ds=ds, fm=fm, k=64, flags=fl + BIDIR + ROT + OFF_RECIPE)
       for p, ds in (("s11", "shrec11"), ("tos", "tosca"), ("s11s", "shrec11_surf"), ("toss", "tosca_surf"))
       for name, fm, fl in (("xyz", "coords", []),
                            ("xyz_so3", "coords", SO3_AUG),
                            ("hks_xyz", "coords_hks", []),
                            ("inv_hks", "coords_normals_hks", ["--invariant"]),
                            ("inv_hks_flat5", "coords_normals_hks", ["--invariant", "--flat", "--node-layers", "5"]))},
    # standard split10 protocol on the surface build: all 10 training meshes per class (val merged in,
    # --no-val), fixed 300 epochs with the cosine schedule, final model tested (no model selection)
    **{f"{p}_{name}_std": dict(ds=ds, fm=fm, k=64, flags=fl + BIDIR + ROT + OFF_RECIPE + ["--no-val"])
       for p, ds in (("s11s", "shrec11_surf"), ("toss", "tosca_surf"))
       for name, fm, fl in (("hks_xyz", "coords_hks", []),
                            ("inv_hks", "coords_normals_hks", ["--invariant"]),
                            ("inv_hks_flat5", "coords_normals_hks", ["--invariant", "--flat", "--node-layers", "5"]))},
    # ---------------- ModelNet40 (rigid CAD shapes, 40 classes) ----------------
    # xyz + normals = the usual input of point-cloud classifiers (aligned protocol); inv_hks = the
    # rotation-invariant model (same result for any rotation of train or test shapes); flat5 = no patches
    **{f"mn_{name}": dict(ds="modelnet40", fm=fm, k=64, flags=MN + fl)
       for name, fm, fl in (("xyz", "coords_normals", []),
                            ("xyz_flat5", "coords_normals", ["--flat", "--node-layers", "5"]),
                            ("inv_hks", "coords_normals_hks", ["--invariant"]),
                            ("inv_hks_flat5", "coords_normals_hks", ["--invariant", "--flat", "--node-layers", "5"]))},
}
STUDIES = {
    "rotation": ["s19p_inv", "s19s_inv", "s25_inv", "s25final_base", "s25final_so3", "s25final_inv"],
    "multiscale19": ["ms19p_gate_shared", "ms19p_gate_sep", "ms19s_gate_shared", "ms19s_gate_sep"],
    "multiscale25": ["ms25_gate_shared", "ms25_gate_sep", "s25_k16", "s25_k64", "s25_k256"],
    "edges": ["s19p_bidir", "s19s_bidir", "s25_bidir", "s25final_inv_bidir", "s25_inv_bidir"],
    "rot25": ["r25_k64", "r25_so3", "r25_inv", "r25_bidir", "r25_inv_bidir", "r25_k16", "r25_k256",
              "r25_ms_gate_shared", "r25_ms_gate_sep", "r25_flat5"],
    "rot25fusion": ["r25_ms_concat_inv_bidir", "r25_ms_mean_inv_bidir"],
    "shrec11": ["s11_xyz", "s11_xyz_so3", "s11_hks_xyz", "s11_inv_hks", "s11_inv_hks_flat5"],   # seeds 1-3
    "tosca":   ["tos_xyz", "tos_xyz_so3", "tos_hks_xyz", "tos_inv_hks", "tos_inv_hks_flat5"],   # seeds 1-4 = folds
    # same arms on the surface build (sbatch jeanzay/build_offmesh.slurm with TOPOLOGY=surface); the
    # xyz arms change too, because edges and patches now follow the surface
    "shrec11_surf": ["s11s_xyz", "s11s_hks_xyz", "s11s_inv_hks", "s11s_inv_hks_flat5"],   # seeds 1-3
    "tosca_surf":   ["toss_xyz", "toss_hks_xyz", "toss_inv_hks", "toss_inv_hks_flat5"],   # seeds 1-4
    "shrec11_std": ["s11s_hks_xyz_std", "s11s_inv_hks_std", "s11s_inv_hks_flat5_std"],   # seeds 1-3
    "tosca_std":   ["toss_hks_xyz_std", "toss_inv_hks_std", "toss_inv_hks_flat5_std"],   # seeds 1-4
    "modelnet40":  ["mn_xyz", "mn_xyz_flat5", "mn_inv_hks", "mn_inv_hks_flat5"],   # seeds 1-3
}


def tasks(study, arms, seeds):
    names = arms or STUDIES[study]
    for a in names:
        if a not in ARMS:
            sys.exit(f"unknown arm {a!r}; choices: {list(ARMS)}")
    return [(a, s) for a in names for s in seeds]


def tag(arm, seed):
    c = ARMS[arm]
    if "ks" in c:
        return f"{c['ds']}_{c['fg']}_ms{'-'.join(map(str, c['ks']))}_{arm}_gvp_h256_s{seed}"
    return f"{c['ds']}_{c.get('fg', c.get('fm'))}_k{c['k']}_{arm}_gvp_h256_s{seed}"


def command(arm, seed, args):
    c = ARMS[arm]
    k0 = c["ks"][0] if "ks" in c else c["k"]
    if c["ds"] in OFF:
        o = OFF[c["ds"]]
        graph_dir = str(Path(args.data_root) / o["graphs"])
        assign_dir = str(Path(args.data_root) / f"{o['graphs']}_patchassign_k{k0}")
        tr, va, te = (str(LABELS / o["split"].format(seed=seed) / f) for f in ("train.csv", "val.csv", "test.csv"))
        if not o.get("val", True):
            va = None
        return _finish(arm, seed, args, c, graph_dir, assign_dir, None, tr, va, te, c["fm"],
                       f"\n     OFF meshes: {o.get('build', 'sbatch jeanzay/build_offmesh.slurm')}")
    graph_dir, assign_dir, tr, te, fmode = resolve_paths(args.data_root, c["ds"], c["fg"], k0)
    va = None
    assign_tmpl = DATASETS[c["ds"]]["assign_tmpl"]
    if c.get("release") == "rot":
        graph_dir = str(Path(args.data_root) / ROT_GRAPHS)
        assign_tmpl = ROT_ASSIGN
        assign_dir = str(Path(args.data_root) / assign_tmpl.format(k=k0))
    if c.get("labels") == "final" or c.get("release") == "rot":
        tr, va, te = (str(LABELS / "shrec25_final" / f) for f in
                      ("train_split.csv", "val_split.csv", "test_labels.csv"))
    multi = [str(Path(args.data_root) / assign_tmpl.format(k=k)) for k in c["ks"]] if "ks" in c else None
    return _finish(arm, seed, args, c, graph_dir, assign_dir, multi, tr, va, te, fmode,
                   "\n     FINAL-release (r25_*) inputs: RELEASE=rot sbatch jeanzay/build_shrec25_graphs.slurm;")


def _finish(arm, seed, args, c, graph_dir, assign_dir, multi, tr, va, te, fmode, hint):
    need = [graph_dir] + (multi if multi else [assign_dir])
    missing = [p for p in need if not os.path.isdir(p)] + \
              [f for f in (tr, va, te) if f and not os.path.isfile(f)]
    if missing:
        sys.exit("[preflight] missing:\n  " + "\n  ".join(missing) +
                 "\n  -> run ./jeanzay/restore_data.sh (and sbatch jeanzay/build_patchassign.slurm for k16/k256);" +
                 hint + "\n     or submit only the arms whose data is present: ARMS=\"...\"")
    out_dir = Path(args.study_root) / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-u", str(TRAIN), "--graph-dir", graph_dir, "--feature-mode", fmode,
           "--node-backbone", "gvp", "--hidden-dim", "256", "--seed", str(seed),
           "--device", "0", "--num-workers", str(args.num_workers),
           "--output-dir", str(out_dir), "--run-name", tag(arm, seed)]
    if multi:
        cmd += ["--multi-assign-dirs"] + multi
    else:
        cmd += ["--assign-dir", assign_dir]
    if tr:
        cmd += ["--train-labels-csv", tr]
    if va:
        cmd += ["--val-labels-csv", va]
    if te:
        cmd += ["--test-labels-csv", te]
    fixed = dict(FIXED)
    if args.smoke:
        fixed.update(epochs=1, patience=1)
    for k, v in fixed.items():
        cmd += ["--" + k.replace("_", "-"), str(v)]
    # smoke: 1 epoch even for arms whose flags set their own budget (OFF_RECIPE); argparse keeps the last value
    return cmd + c["flags"] + (["--epochs", "1", "--patience", "1"] if args.smoke else [])


def cmd_plan(args):
    t = tasks(args.study, args.arms, args.seeds)
    for arm in dict.fromkeys(a for a, _ in t):   # preflight: refuse to submit if any arm lacks data
        command(arm, t[0][1], args)
    for i, (a, s) in enumerate(t):
        print(f"  [{i:3d}] {tag(a, s)}")
    print(f"TASKS={len(t)}")


def cmd_run(args):
    t = tasks(args.study, args.arms, args.seeds)
    if not 0 <= args.task_id < len(t):
        sys.exit(f"--task-id {args.task_id} out of range [0, {len(t)})")
    arm, seed = t[args.task_id]
    out = Path(args.study_root) / "runs" / tag(arm, seed) / "final_results.json"
    if out.exists() and not args.smoke:
        print(f"[fw] {tag(arm, seed)} already finished, skipping")
        return
    cmd = command(arm, seed, args)
    print("[fw] " + " ".join(cmd), flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd)
    print(f"[fw] task {args.task_id} {tag(arm, seed)} rc={rc} wall={(time.time() - t0) / 60:.1f} min", flush=True)
    sys.exit(rc)


def cmd_agg(args):
    rows, by_arm = [], defaultdict(list)
    for fr in sorted((Path(args.study_root) / "runs").glob("*/final_results.json")):
        d = json.load(open(fr))
        m, c = d["final_test_metrics"], d["config"]
        arm = next((a for a in ARMS if f"_{a}_gvp_" in fr.parent.name), "?")
        rot = (d.get("rotation_test") or {}).get("mean", {})
        r = {"run": fr.parent.name, "arm": arm, "seed": c.get("seed"), "n_params": d.get("n_params"),
             "epochs_run": d.get("epochs_run"), "acc": m.get("accuracy"), "f1w": m.get("f1_weighted"),
             "f1m_present": m.get("f1_macro_present"), "bal_present": m.get("balanced_accuracy_present"),
             "mAP": m.get("mAP"), "rot_acc": rot.get("accuracy"), "rot_f1w": rot.get("f1_weighted"),
             "min_per_run": (d.get("train_time_sec") or 0) / 60}
        rows.append(r)
        by_arm[arm].append(r)
    if not rows:
        sys.exit(f"no finished runs under {args.study_root}/runs")
    keys = list(rows[0])
    with open(Path(args.study_root) / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def ms(v):
        v = [x for x in v if x is not None]
        return f"{np.mean(v):.4f} ± {np.std(v):.4f}" if v else "-"
    L = [f"# {Path(args.study_root).name}\n",
         "| arm | runs | params | F1w | acc | macro-F1 (present) | bal. acc (present) | mAP | F1w rotated | acc rotated | min/run |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, rs in sorted(by_arm.items()):
        L.append(f"| {arm} | {len(rs)} | {rs[0]['n_params']:,} | {ms([r['f1w'] for r in rs])} | "
                 f"{ms([r['acc'] for r in rs])} | {ms([r['f1m_present'] for r in rs])} | "
                 f"{ms([r['bal_present'] for r in rs])} | {ms([r['mAP'] for r in rs])} | "
                 f"{ms([r['rot_f1w'] for r in rs])} | {ms([r['rot_acc'] for r in rs])} | "
                 f"{np.mean([r['min_per_run'] for r in rs]):.0f} |")
    (Path(args.study_root) / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["plan", "run", "agg"], required=True)
    ap.add_argument("--study", choices=list(STUDIES), required=True)
    ap.add_argument("--arms", nargs="*", default=None, help="subset of the study's arms")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(1, 11)))
    ap.add_argument("--task-id", type=int, default=-1)
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT", os.environ.get("WORK", ".")))
    ap.add_argument("--study-root", default=None, help="default: runs/fw_<study>")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="1 epoch, for a quick end-to-end check")
    args = ap.parse_args()
    args.study_root = args.study_root or str(REPO / "runs" / f"fw_{args.study}{'_smoke' if args.smoke else ''}")
    {"plan": cmd_plan, "run": cmd_run, "agg": cmd_agg}[args.mode](args)


if __name__ == "__main__":
    main()
