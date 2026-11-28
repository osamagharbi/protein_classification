#!/usr/bin/env python3
"""Untrained HKS baseline for SHREC2011 / TOSCA: how much of the task do the input features solve?

Each mesh becomes one fixed descriptor built from the 16-channel HKS stored at its 1,024 graph
vertices: per channel, a 16-bin histogram (bin edges = 1st..99th percentile of the training
meshes' values) plus mean and standard deviation. Two classifiers, both trained on train + val
(the standard split10 protocol trains on all 10 meshes per class):
  * 1-NN with L1 distance on the histograms;
  * logistic regression on the standardised descriptor (sklearn).
Nothing is learned from xyz, so the score is rotation-invariant and depends only on how stable
the HKS is across poses. Run it on both graph builds to compare them:
  offmesh_<ds>       --topology knn      (HKS of the 3D kNN graph)
  offmesh_<ds>_surf  --topology surface  (HKS of the mesh surface)

  python tools/offmesh/hks_baseline.py --data-root $SCRATCH/fw_data
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

LABELS = Path(__file__).resolve().parents[2] / "data_labels"
SPLITS = {"shrec11": ("shrec11/split10_seed{s}", (1, 2, 3)), "tosca": ("tosca/cv4_fold{s}", (1, 2, 3, 4))}
BINS = 16


def read_split(folder: Path, name: str):
    with open(folder / f"{name}.csv") as f:
        return [(r["protein_id"], int(r["class_id"])) for r in csv.DictReader(f)]


def descriptors(hks_by_id, ids, edges):
    out = []
    for gid in ids:
        h = hks_by_id[gid]
        hist = [np.histogram(np.clip(h[:, c], edges[c][0], edges[c][-1]), bins=edges[c])[0] / len(h)
                for c in range(h.shape[1])]
        out.append(np.concatenate([np.concatenate(hist), h.mean(axis=0), h.std(axis=0)]))
    return np.asarray(out)


def evaluate(hks_by_id, folder: Path):
    train = read_split(folder, "train") + read_split(folder, "val")
    test = read_split(folder, "test")
    tr_ids, ytr = zip(*train)
    te_ids, yte = zip(*test)
    ytr, yte = np.asarray(ytr), np.asarray(yte)
    pooled = np.concatenate([hks_by_id[g] for g in tr_ids])
    edges = [np.unique(np.percentile(pooled[:, c], np.linspace(1, 99, BINS + 1))) for c in range(pooled.shape[1])]
    Xtr, Xte = descriptors(hks_by_id, tr_ids, edges), descriptors(hks_by_id, te_ids, edges)
    nh = sum(len(e) - 1 for e in edges)
    d = np.abs(Xte[:, None, :nh] - Xtr[None, :, :nh]).sum(axis=2)
    res = {"1nn_l1": float((ytr[d.argmin(axis=1)] == yte).mean())}
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(Xtr), ytr)
        res["logreg"] = float((clf.predict(sc.transform(Xte)) == yte).mean())
    except ImportError:
        pass
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--datasets", nargs="+", default=["shrec11", "tosca"], choices=list(SPLITS))
    ap.add_argument("--builds", nargs="+", default=["", "_surf"],
                    help="graph-folder suffixes: '' = offmesh_<ds> (kNN), '_surf' = offmesh_<ds>_surf")
    ap.add_argument("--out", default=None, help="optional JSON file for the per-split numbers")
    args = ap.parse_args()

    report = {}
    print("| dataset | graphs | splits | 1-NN L1 (acc) | logistic regression (acc) |\n|---|---|---|---|---|")
    for ds in args.datasets:
        tmpl, seeds = SPLITS[ds]
        for suffix in args.builds:
            gdir = Path(args.data_root) / f"offmesh_{ds}{suffix}" / "all"
            if not gdir.is_dir():
                print(f"| {ds} | offmesh_{ds}{suffix} | missing | | |")
                continue
            hks = {p.stem: torch.load(p, map_location="cpu", weights_only=False)["hks"].numpy().astype(np.float64)
                   for p in sorted(gdir.glob("*.pt"))}
            runs = [evaluate(hks, LABELS / tmpl.format(s=s)) for s in seeds]
            report[f"offmesh_{ds}{suffix}"] = runs
            cells = []
            for key in ("1nn_l1", "logreg"):
                v = [r[key] for r in runs if key in r]
                cells.append(f"{np.mean(v):.4f} ± {np.std(v, ddof=1):.4f}" if len(v) > 1 else "n/a")
            print(f"| {ds} | offmesh_{ds}{suffix} | {len(runs)} | {cells[0]} | {cells[1]} |")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
