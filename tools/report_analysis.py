#!/usr/bin/env python3
"""Numbers for the report's technical appendix, from the finished fw studies (runs/fw_<study>/).

  seeds    (CPU, seconds; reads final_results.json only)
           per-seed table of every arm of every study, mean ± sd (n-1) and 95 % CI per arm,
           Welch t-tests for the comparisons the report makes (PAIRS), compute cost
           (parameters, epochs, best epoch, minutes) and learning curves averaged over seeds.
  classes  (GPU recommended; loads best_model.pt, inference on the test set)
           SHREC2025 final release: per-class F1 against training-set size, F1 by
           class-frequency bin for each arm (does the patch stage help rare classes?), where
           the errors are, the most frequent confusions, and what the multi-scale gate does.
  report   writes <out>/report_analysis.md from whatever the two stages produced.

  python tools/report_analysis.py seeds   --out runs/report_analysis
  python tools/report_analysis.py classes --out runs/report_analysis      # sbatch jeanzay/report_analysis.slurm
  python tools/report_analysis.py report  --out runs/report_analysis
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))


def load_grid():
    spec = importlib.util.spec_from_file_location("fw_grid", REPO / "jeanzay" / "fw_grid.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = load_grid()
METRICS = [("f1w", "f1_weighted"), ("acc", "accuracy"), ("f1m", "f1_macro_present"),
           ("bal", "balanced_accuracy_present"), ("mAP", "mAP")]
# comparisons made in the report: (arm a, arm b); a t-test on the seed values of each metric
PAIRS = [
    ("r25_inv_bidir", "r25_k64"), ("r25_inv_bidir", "r25_inv"), ("r25_inv_bidir", "r25_so3"),
    ("r25_inv", "r25_so3"), ("r25_so3", "r25_k64"), ("r25_bidir", "r25_k64"),
    ("r25_k64", "r25_flat5"), ("r25_k64", "r25_k16"), ("r25_k64", "r25_k256"),
    ("r25_ms_gate_shared", "r25_k64"), ("r25_ms_gate_sep", "r25_k64"),
    ("r25_ms_concat_inv_bidir", "r25_inv_bidir"), ("r25_ms_mean_inv_bidir", "r25_inv_bidir"),
    ("s25_inv_bidir", "s25_bidir"), ("ms25_gate_shared", "s25_k64"), ("ms25_gate_sep", "s25_k64"),
    ("s11s_inv_hks_std", "s11s_inv_hks_flat5_std"), ("toss_inv_hks_std", "toss_inv_hks_flat5_std"),
    ("s11s_inv_hks_std", "s11s_hks_xyz_std"), ("toss_inv_hks_std", "toss_hks_xyz_std"),
    ("s11s_inv_hks_std", "s11s_inv_hks"), ("toss_inv_hks_std", "toss_inv_hks"),
    ("s11s_inv_hks", "s11_inv_hks"), ("toss_inv_hks", "tos_inv_hks"),
]
CLASS_ARMS = ["r25_inv_bidir", "r25_k64", "r25_flat5", "r25_inv", "r25_so3",
              "r25_ms_gate_shared", "r25_ms_gate_sep"]
BINS = [(1, 9), (10, 29), (30, 99), (100, 10 ** 9)]


def bin_name(lo, hi):
    return f"{lo}+" if hi >= 10 ** 9 else f"{lo}-{hi}"


# --------------------------------------------------------------------------- #
# run discovery
# --------------------------------------------------------------------------- #
RUNS_ROOT = REPO / "runs"


def arm_runs(seeds=range(1, 11)):
    """arm -> {seed: run_dir} for every finished run of every study (no smoke runs)."""
    out = defaultdict(dict)
    for study, arms in G.STUDIES.items():
        root = RUNS_ROOT / f"fw_{study}" / "runs"
        if not root.is_dir():
            continue
        for arm in arms:
            for s in seeds:
                d = root / G.tag(arm, s)
                if (d / "final_results.json").exists():
                    out[arm][s] = d
    return out


def study_of(arm):
    return next((s for s, arms in G.STUDIES.items() if arm in arms), "?")


# --------------------------------------------------------------------------- #
# stage 1: seeds
# --------------------------------------------------------------------------- #
def mean_sd_ci(v):
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return None
    m = float(v.mean())
    sd = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
    if len(v) > 1:
        from scipy.stats import t
        half = float(t.ppf(0.975, len(v) - 1) * sd / math.sqrt(len(v)))
    else:
        half = float("nan")
    return {"n": len(v), "mean": m, "sd": sd, "ci95": half}


def welch(a, b):
    from scipy.stats import ttest_ind
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return None
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    if va + vb == 0:
        return {"diff": float(a.mean() - b.mean()), "t": float("inf"), "df": float("nan"), "p": 0.0}
    r = ttest_ind(a, b, equal_var=False)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return {"diff": float(a.mean() - b.mean()), "t": float(r.statistic), "df": float(df), "p": float(r.pvalue)}


def stage_seeds(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = arm_runs()
    rows, per_arm, curves = [], defaultdict(lambda: defaultdict(list)), {}
    for arm in sorted(runs, key=lambda a: (study_of(a), a)):
        hist = []
        for s, d in sorted(runs[arm].items()):
            j = json.load(open(d / "final_results.json"))
            m = j["final_test_metrics"]
            rot = (j.get("rotation_test") or {}).get("mean") or {}
            r = {"study": study_of(arm), "arm": arm, "seed": s,
                 **{k: m.get(src) for k, src in METRICS},
                 "rot_f1w": rot.get("f1_weighted"), "rot_acc": rot.get("accuracy"),
                 "params": j.get("n_params"), "epochs_run": j.get("epochs_run"),
                 "best_epoch": j.get("best_epoch"), "minutes": (j.get("train_time_sec") or 0) / 60}
            rows.append(r)
            for k, v in r.items():
                if k not in ("study", "arm", "seed"):
                    per_arm[arm][k].append(v)
            hist.append(j.get("history") or [])
        # learning curves: mean over seeds, per epoch, while at least one seed is still running
        L = max((len(h) for h in hist), default=0)
        cur = []
        for e in range(L):
            pts = [h[e] for h in hist if len(h) > e]
            def avg(part, key):
                v = [p[part][key] for p in pts if p.get(part) and key in p[part]]
                return float(np.mean(v)) if v else None
            cur.append({"epoch": e + 1, "n": len(pts), "train_loss": avg("train", "loss"),
                        "train_acc": avg("train", "accuracy"), "val_loss": avg("val", "loss"),
                        "val_acc": avg("val", "accuracy"), "val_f1m": avg("val", "f1_macro")})
        curves[arm] = cur
    with open(out / "per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["arm"])
        w.writeheader()
        w.writerows(rows)
    summary = {a: {k: mean_sd_ci(v) for k, v in d.items()} for a, d in per_arm.items()}
    tests = []
    for a, b in PAIRS:
        if a in per_arm and b in per_arm:
            for k, _ in METRICS[:3]:
                r = welch(per_arm[a][k], per_arm[b][k])
                if r:
                    tests.append({"a": a, "b": b, "metric": k, "n_a": len(per_arm[a][k]),
                                  "n_b": len(per_arm[b][k]), **r})
    json.dump({"summary": summary, "tests": tests, "curves": curves}, open(out / "seeds.json", "w"), indent=1)
    print(f"[seeds] {len(rows)} runs, {len(per_arm)} arms, {len(tests)} tests -> {out}")


# --------------------------------------------------------------------------- #
# stage 2: classes
# --------------------------------------------------------------------------- #
def stage_classes(args):
    import torch
    import ensemble_attribution as EA
    import classify_hierarchical_gnn as C
    out = Path(args.out)
    pdir = out / "preds"
    pdir.mkdir(parents=True, exist_ok=True)
    runs = arm_runs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ea_args = argparse.Namespace(data_root=None, max_test_graphs=args.max_test_graphs, batch_size=64,
                                 num_workers=args.num_workers, rotations=0)
    train_counts = None
    for arm in args.arms:
        for s, d in sorted(runs.get(arm, {}).items()):
            f = pdir / f"{d.name}.npz"
            cfg = json.load(open(d / "final_results.json"))["config"]
            if train_counts is None:
                tl, _ = C.load_labels(cfg["graph_dir"], "train", cfg.get("train_labels_csv"))
                train_counts = Counter(int(v) for v in tl.values())
                json.dump({str(k): v for k, v in sorted(train_counts.items())},
                          open(out / "train_counts.json", "w"))
            if f.exists():
                continue
            z = EA.predict_run(d, cfg, ea_args, device)
            np.savez_compressed(f, **z)
            acc = float((z["probs"].argmax(1) == z["labels"]).mean())
            print(f"  {d.name}: n={len(z['labels'])} acc={acc:.4f}", flush=True)
    analyse_classes(args, runs)


def analyse_classes(args, runs):
    from sklearn.metrics import f1_score, confusion_matrix
    out = Path(args.out)
    counts = {int(k): v for k, v in json.load(open(out / "train_counts.json")).items()}
    res = {"bins": [bin_name(*b) for b in BINS], "arms": {}}
    pooled_conf, best_arm = None, None
    for arm in args.arms:
        per_seed = []
        for s, d in sorted(runs.get(arm, {}).items()):
            f = out / "preds" / f"{d.name}.npz"
            if f.exists():
                per_seed.append(dict(np.load(f)))
        if not per_seed:
            continue
        classes = sorted(set(int(v) for v in per_seed[0]["labels"]))
        f1s = np.array([f1_score(z["labels"], z["probs"].argmax(1), labels=classes, average=None,
                                 zero_division=0) for z in per_seed])          # [seeds, classes]
        test_n = Counter(int(v) for v in per_seed[0]["labels"])
        bins = []
        for lo, hi in BINS:
            idx = [i for i, c in enumerate(classes) if lo <= counts.get(c, 0) <= hi]
            if not idx:
                bins.append(None)
                continue
            per = f1s[:, idx].mean(axis=1)
            bins.append({"classes": len(idx), "test": int(sum(test_n[classes[i]] for i in idx)),
                         "f1": float(per.mean()), "sd": float(per.std(ddof=1)) if len(per) > 1 else None})
        z0 = per_seed[0]
        err_total = sum(int((z["probs"].argmax(1) != z["labels"]).sum()) for z in per_seed)
        rare = {c for c in classes if counts.get(c, 0) < 30}
        err_rare = sum(int(((z["probs"].argmax(1) != z["labels"]) & np.isin(z["labels"], list(rare))).sum())
                       for z in per_seed)
        entry = {"seeds": len(per_seed), "bins": bins,
                 "errors_from_classes_under_30_train": err_rare / max(err_total, 1),
                 "test_share_of_classes_under_30_train": float(np.isin(z0["labels"], list(rare)).mean()),
                 "per_class": [{"class": c, "train": counts.get(c, 0), "test": test_n[c],
                                "f1": float(f1s[:, i].mean())} for i, c in enumerate(classes)]}
        if "gates" in z0:
            g = np.concatenate([z["gates"] for z in per_seed])                  # [seeds*N, S]
            labs = np.concatenate([z["labels"] for z in per_seed])
            entry["gate"] = {"mean": g.mean(0).tolist(), "share_max_over_0.9": float((g.max(1) > 0.9).mean()),
                             "entropy": float((-(g * np.log(g + 1e-12)).sum(1)).mean()),
                             "dominant_share": np.bincount(g.argmax(1), minlength=g.shape[1]).tolist(),
                             "mean_by_bin": [g[np.isin(labs, [c for c in classes if lo <= counts.get(c, 0) <= hi])]
                                             .mean(0).tolist() for lo, hi in BINS]}
        res["arms"][arm] = entry
        if best_arm is None:
            best_arm = arm
            allc = sorted(set(classes) | set(int(p) for z in per_seed for p in z["probs"].argmax(1)))
            pooled_conf = sum(confusion_matrix(z["labels"], z["probs"].argmax(1), labels=allc) for z in per_seed)
            conf_labels, conf_seeds = allc, len(per_seed)
    if pooled_conf is not None:
        off = pooled_conf.copy()
        np.fill_diagonal(off, 0)
        row = pooled_conf.sum(1)
        top = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1][:15], off.shape))[0]
        res["confusions"] = {"arm": best_arm, "seeds": conf_seeds, "pairs": [
            {"true": conf_labels[i], "pred": conf_labels[j], "train_true": counts.get(conf_labels[i], 0),
             "train_pred": counts.get(conf_labels[j], 0), "per_seed": off[i, j] / conf_seeds,
             "share_of_true": off[i, j] / max(row[i], 1)} for i, j in top if off[i, j] > 0]}
    json.dump(res, open(out / "classes.json", "w"), indent=1)
    print(f"[classes] arms {list(res['arms'])} -> {out / 'classes.json'}")


# --------------------------------------------------------------------------- #
# stage 3: report
# --------------------------------------------------------------------------- #
def fmt(x, nd=3):
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def stage_report(args):
    out = Path(args.out)
    L = ["# Report analysis\n"]
    if (out / "seeds.json").exists():
        S = json.load(open(out / "seeds.json"))
        L += ["## Per arm (mean ± sd over seeds, [95% CI half-width])\n",
              "| study | arm | n | F1w | acc | macro-F1 | mAP | F1w rotated | params | epochs | best ep | min |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm, d in sorted(S["summary"].items(), key=lambda kv: (study_of(kv[0]), kv[0])):
            def c(k):
                v = d.get(k)
                return "-" if not v else f"{v['mean']:.4f} ± {fmt(v['sd'], 4)} [{fmt(v['ci95'], 4)}]"
            def m0(k, nd=0):
                v = d.get(k)
                return "-" if not v else f"{v['mean']:,.{nd}f}"
            L.append(f"| {study_of(arm)} | {arm} | {d['f1w']['n'] if d.get('f1w') else 0} | {c('f1w')} | {c('acc')} | "
                     f"{c('f1m')} | {c('mAP')} | {c('rot_f1w')} | {m0('params')} | {m0('epochs_run')} | "
                     f"{m0('best_epoch')} | {m0('minutes', 1)} |")
        L += ["\n## Welch t-tests (a − b)\n", "| a | b | metric | n | diff | t | df | p |",
              "|---|---|---|---|---|---|---|---|"]
        for t in S["tests"]:
            L.append(f"| {t['a']} | {t['b']} | {t['metric']} | {t['n_a']}/{t['n_b']} | {t['diff']:+.4f} | "
                     f"{fmt(t['t'], 2)} | {fmt(t['df'], 1)} | {fmt(t['p'], 4)} |")
        L += ["\n## Learning curves (mean over seeds; every 10th epoch)\n",
              "| arm | epoch | seeds still running | train loss | train acc | val loss | val acc | val macro-F1 |",
              "|---|---|---|---|---|---|---|---|"]
        for arm in [a for a in ("r25_inv_bidir", "r25_k64", "r25_flat5", "s11s_inv_hks_std", "toss_inv_hks")
                    if a in S["curves"]]:
            for p in S["curves"][arm]:
                if p["epoch"] == 1 or p["epoch"] % 10 == 0 or p["epoch"] == len(S["curves"][arm]):
                    L.append(f"| {arm} | {p['epoch']} | {p['n']} | {fmt(p['train_loss'])} | {fmt(p['train_acc'])} | "
                             f"{fmt(p['val_loss'])} | {fmt(p['val_acc'])} | {fmt(p['val_f1m'])} |")
    if (out / "classes.json").exists():
        R = json.load(open(out / "classes.json"))
        L += ["\n## SHREC2025 final: macro-F1 by training-set size of the class\n",
              "| arm | seeds | " + " | ".join(f"{b} train" for b in R["bins"]) +
              " | errors from classes < 30 train | their share of the test set |",
              "|---|---|" + "---|" * len(R["bins"]) + "---|---|"]
        first = next(iter(R["arms"].values()), None)
        if first:
            L.append("| (classes / test surfaces) | | " + " | ".join(
                f"{b['classes']} / {b['test']}" if b else "-" for b in first["bins"]) + " | | |")
        for arm, e in R["arms"].items():
            L.append(f"| {arm} | {e['seeds']} | " + " | ".join(
                f"{b['f1']:.3f} ± {fmt(b['sd'])}" if b else "-" for b in e["bins"]) +
                f" | {e['errors_from_classes_under_30_train']:.1%} | {e['test_share_of_classes_under_30_train']:.1%} |")
        if "confusions" in R:
            C_ = R["confusions"]
            L += [f"\n## Most frequent confusions ({C_['arm']}, mean errors per seed over {C_['seeds']} seeds)\n",
                  "| true class (train n) | predicted (train n) | errors per seed | share of the true class |",
                  "|---|---|---|---|"]
            for p in C_["pairs"]:
                L.append(f"| {p['true']} ({p['train_true']}) | {p['pred']} ({p['train_pred']}) | "
                         f"{p['per_seed']:.1f} | {p['share_of_true']:.0%} |")
        for arm, e in R["arms"].items():
            if "gate" in e:
                g = e["gate"]
                L += [f"\n## Gate of {arm} (k = 16 / 64 / 256)\n",
                      f"- mean weight: {' / '.join(f'{x:.2f}' for x in g['mean'])}",
                      f"- one scale above 0.9 for {g['share_max_over_0.9']:.0%} of test proteins; entropy {g['entropy']:.2f} "
                      f"(uniform = {math.log(len(g['mean'])):.2f})",
                      f"- dominant scale counts: {g['dominant_share']}",
                      "- mean weight by class-size bin: " + "; ".join(
                          f"{b}: {' / '.join(f'{x:.2f}' for x in m)}" for b, m in zip(R["bins"], g["mean_by_bin"]))]
        best = next(iter(R["arms"].items()), None)
        if best:
            pcs = sorted(best[1]["per_class"], key=lambda r: r["f1"])
            L += [f"\n## Worst 15 classes ({best[0]})\n", "| class | train | test | F1 |", "|---|---|---|---|"]
            L += [f"| {r['class']} | {r['train']} | {r['test']} | {r['f1']:.3f} |" for r in pcs[:15]]
            from scipy.stats import spearmanr
            rho = spearmanr([r["train"] for r in pcs], [r["f1"] for r in pcs])
            L.append(f"\nSpearman correlation of per-class F1 with training-set size: {rho.statistic:.2f} "
                     f"(p = {rho.pvalue:.1e}, {len(pcs)} classes).")
    (out / "report_analysis.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["seeds", "classes", "report"])
    ap.add_argument("--out", default=str(REPO / "runs" / "report_analysis"))
    ap.add_argument("--runs-root", default=str(REPO / "runs"), help="folder holding the fw_<study> folders")
    ap.add_argument("--arms", nargs="+", default=CLASS_ARMS, help="classes stage: arms to predict (first = confusions)")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--max-test-graphs", type=int, default=0, help="debug: first N test graphs only")
    args = ap.parse_args()
    global RUNS_ROOT
    RUNS_ROOT = Path(args.runs_root)
    {"seeds": stage_seeds, "classes": stage_classes, "report": stage_report}[args.stage](args)


if __name__ == "__main__":
    main()
