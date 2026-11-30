#!/usr/bin/env python3
"""Step 1: which patches drive the prediction, and can the maps be trusted?

  verify  the checkpoint reproduces its recorded test metrics; occlusion with nothing removed = core model
  maps    per surface: logits after cutting each patch (k=64), each patch + its neighbours, each k=16 and
          k=256 region (same k=64 model: the regions are only the occluders), after blanking feature groups
          (potential / position / curvature), patch embeddings, patch descriptors
  curves  deletion and insertion curves for several patch rankings, on an equal-area (node fraction) axis
  report  gates G1-G4 below, summary.md + summary.json

Score of a region = drop of log p(predicted class) when the region is cut.
Gates (fixed before the first run; predicted class, mean over seeds, 95 % CI from a bootstrap over distinct proteins):
  G1 reproduction  test accuracy and weighted F1 within 0.001 of the recorded values, for every seed
  G2 faithfulness  deletion AOPC: own ranking - random ranking > 0 AND ranking from the OTHER seeds - random > 0
  G3 not a shortcut  the other-seed ranking beats radius, size, |potential| and curvature rankings (CI > 0 for each)
  G4 stability     median Spearman of the maps of two seeds >= 0.5, and above the one with an untrained network
"""
import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K  # noqa: E402

FRACS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7]
ORDERS = ["own", "other", "wins", "radius", "size", "potential", "curvature", "rand0", "rand1", "rand2", "own_rev"]
SHARD = 250


class Items(Dataset):
    """Core dataset items + the k=16 / k=256 region ids of the same graph (optional)."""

    def __init__(self, ds, region_dirs):
        self.ds, self.region_dirs = ds, region_dirs

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        gn, gp, y = self.ds[i]
        _, path, _ = self.ds.items[i]
        regs = {}
        for k, d in self.region_dirs.items():
            f = Path(d) / path.parent.name / path.name
            regs[k] = torch.load(f, map_location="cpu", weights_only=False)["patch_ids"].long()
        return self.ds.items[i][0], gn, gp, int(y), regs


def loader(ds, region_dirs, idx, workers):
    sub = torch.utils.data.Subset(Items(ds, region_dirs), idx)
    return DataLoader(sub, batch_size=1, shuffle=False, num_workers=workers, collate_fn=lambda b: b[0])


def region_dirs(cfg, data_root):
    """Sidecar folders with k = 16 / 256 next to the k = 64 one the model was trained with."""
    base = Path(data_root) / Path(cfg["assign_dir"]).name if data_root else Path(cfg["assign_dir"])
    out = {}
    for k in (16, 256):
        d = base.parent / base.name.replace("_k64", f"_k{k}")
        if d.is_dir() and d != base:
            out[k] = d
    return out


def ctx(a, run=None, random_init=False):
    model, cfg, res = K.load_run(run or a.run, a.device, random_init)
    labels = K.labels_of(a.split, a.labels)
    ds = K.dataset(cfg, a.split, labels, a.data_root)
    if a.limit:
        ds.items = ds.items[:a.limit]
    return model, cfg, res, ds


def descriptors(s, xyz_sl):
    """Per-patch descriptors and the node counts used as 'area'."""
    cnt = torch.bincount(s.pid, minlength=s.P).clamp(min=1).float()
    mean = lambda v: torch.zeros(s.P, device=v.device).index_add_(0, s.pid, v) / cnt
    xyz = s.attr[:, xyz_sl]
    cen = torch.zeros(s.P, 3, device=xyz.device).index_add_(0, s.pid, xyz) / cnt[:, None]
    return {"size": cnt, "radius": mean(xyz.norm(dim=1)), "potential": mean(s.attr[:, 0].abs()),
            "curvature": mean(s.attr[:, 13])}, cen


def feature_means(model, cfg, a):
    """Mean of each node-input column over 300 training surfaces (the 'blank' value for feature occlusion)."""
    f = Path(a.out) / "feature_means.npy"
    if f.exists():
        return torch.from_numpy(np.load(f)).to(a.device)
    ds = K.dataset(cfg, "train", K.labels_of("train", a.labels), a.data_root)
    idx = np.random.default_rng(0).permutation(len(ds))[:300]
    ms = [model.node_input(ds[int(i)][0].ndata["attr"].to(a.device)).mean(0).cpu() for i in idx]
    m = torch.stack(ms).mean(0)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.save(f, m.numpy())
    return m.to(a.device)


# ---------------------------------------------------------------- verify
def cmd_verify(a):
    from sklearn.metrics import accuracy_score, f1_score
    bad = []
    for run in a.runs:
        model, cfg, res, ds = ctx(a, run)
        y, p, dmax = [], [], 0.0
        dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=a.workers, collate_fn=K.C.collate)
        with torch.no_grad():
            for b, (bn, bp, gpid, yy) in enumerate(dl):
                z = model(bn.to(a.device), bp.to(a.device), gpid.to(a.device))
                if b == 0:
                    for i in range(min(8, len(yy))):
                        gn, gp, _ = ds[i]
                        dmax = max(dmax, float((K.forward(model, K.Surface(gn, gp, a.device))[0] - z[i]).abs().max()))
                y += yy.tolist()
                p += z.argmax(1).cpu().tolist()
        got = {"accuracy": accuracy_score(y, p), "f1_weighted": f1_score(y, p, average="weighted", zero_division=0)}
        rec = {k: res["final_test_metrics"][k] for k in got}
        ok = (all(abs(got[k] - rec[k]) <= 1e-3 for k in got) or bool(a.limit)) and dmax < 1e-2
        print(f"  {Path(run).name}: " + ", ".join(f"{k} {got[k]:.5f} (recorded {rec[k]:.5f})" for k in got) +
              f", occlusion forward vs core {dmax:.1e}  {'ok' if ok else 'FAILED'}", flush=True)
        (Path(a.out) / "verify").mkdir(parents=True, exist_ok=True)
        json.dump({"got": got, "recorded": rec, "ok": bool(ok), "n": len(y)},
                  open(Path(a.out) / "verify" / f"{Path(run).name}.json", "w"), indent=1)
        bad += [] if ok else [run]
    if bad:
        sys.exit(f"!! reproduction failed: {bad}")


# ---------------------------------------------------------------- maps
def pad(x, n):
    x = x.float().cpu().numpy()
    return np.concatenate([x, np.full((n - len(x),) + x.shape[1:], np.nan, np.float32)]) if len(x) < n else x


def one_map(model, cfg, s, regs, means, full, xyz_sl):
    chunk = 64
    eye = torch.eye(s.P, dtype=torch.bool, device=s.attr.device)
    z0, ph0, ph = K.forward(model, s, want=("logits", "ph0", "ph"))
    desc, cen = descriptors(s, xyz_sl)
    wins = torch.bincount(ph[0].argmax(0), minlength=s.P).float()
    out = {"full": z0[0].cpu().numpy(), "occ64": pad(K.forward_chunks(model, s, s.patch_masks(eye), chunk=chunk), 64),
           "ph0": pad(ph0[0], 64), "cen": pad(cen, 64), "wins": pad(wins, 64),
           **{k: pad(v, 64) for k, v in desc.items()}}
    if not full:
        return out
    ring = eye.clone()
    ring[s.psrc, s.pdst] = True
    out["ring64"] = pad(K.forward_chunks(model, s, s.patch_masks(ring), chunk=chunk), 64)
    for k, rid in regs.items():
        rid = rid.to(s.attr.device)
        keep = rid[None, :] != torch.arange(int(rid.max()) + 1, device=rid.device)[:, None]
        out[f"occ{k}"] = pad(K.forward_chunks(model, s, keep, chunk=chunk), k)
    x = model.node_input(s.attr)
    glob = x.repeat(len(K.FEATURE_GROUPS), 1, 1)
    for j, cols in enumerate(K.FEATURE_GROUPS.values()):
        glob[j][:, cols] = means[cols]
    out["feat"] = K.forward_chunks(model, s, feat=glob, chunk=chunk).cpu().numpy()
    per = []
    for cols in K.FEATURE_GROUPS.values():
        v = x.repeat(s.P, 1, 1)
        m = torch.zeros(s.P, s.N, dtype=torch.bool, device=x.device)
        m[s.pid, torch.arange(s.N, device=x.device)] = True
        for c in cols:
            v[..., c] = torch.where(m, means[c], v[..., c])
        per.append(pad(K.forward_chunks(model, s, feat=v, chunk=chunk), 64))
    out["feat64"] = np.stack(per, 1)
    return out


def cmd_maps(a):
    model, cfg, _, ds = ctx(a, random_init=a.random_init)
    tag = Path(a.run).name + ("_untrained" if a.random_init else "")
    out = Path(a.out) / "maps" / a.split / tag
    out.mkdir(parents=True, exist_ok=True)
    xyz_sl, _ = K.C.xyz_nor_slices(cfg["feature_mode"])
    full = a.split == "test" and not a.random_init
    regs = region_dirs(cfg, a.data_root) if full else {}
    means = feature_means(model, cfg, a) if full else None
    print(f"maps {a.split} {tag}: {len(ds)} surfaces, extra occluders k={sorted(regs)}", flush=True)
    t0 = time.time()
    for lo in range(0, len(ds), SHARD):
        f = out / f"part_{lo // SHARD:03d}.npz"
        if f.exists():
            continue
        rows, ids, ys = defaultdict(list), [], []
        for gid, gn, gp, y, rg in loader(ds, regs, range(lo, min(lo + SHARD, len(ds))), a.workers):
            s = K.Surface(gn, gp, a.device)
            if s.P > 64:
                sys.exit(f"!! {gid}: {s.P} patches")
            for k, v in one_map(model, cfg, s, rg, means, full, xyz_sl).items():
                rows[k].append(v)
            ids.append(gid)
            ys.append(y)
        arr = {k: np.stack(v).astype(np.float16 if k in ("ph0", "feat64", "occ256") else np.float32) for k, v in rows.items()}
        tmp = f.with_suffix(".tmp.npz")
        np.savez(tmp, ids=np.array(ids), y=np.array(ys), **arr)
        tmp.replace(f)
        done = min(lo + SHARD, len(ds))
        print(f"  {done}/{len(ds)}  {(time.time() - t0) / 60:.1f} min", flush=True)


def load_maps(out, split, tag, keys=None):
    parts = sorted((Path(out) / "maps" / split / tag).glob("part_*.npz"))
    parts = [p for p in parts if not p.name.endswith(".tmp.npz")]
    if not parts:
        raise SystemExit(f"!! no maps for {split}/{tag}")
    z = [np.load(p, allow_pickle=False) for p in parts]
    keys = keys or z[0].files
    return {k: np.concatenate([x[k] for x in z]) for k in set(keys) | {"ids", "y"} if k in z[0].files}


def lp(z, c):
    """log p(class c) for logits z [..., C] (NaN rows stay NaN); c broadcast over the surfaces (axis 0)."""
    z = z.astype(np.float64)
    m = z.max(-1, keepdims=True)
    l = z - m - np.log(np.exp(z - m).sum(-1, keepdims=True))
    return np.take_along_axis(l, np.broadcast_to(c.reshape((-1,) + (1,) * (z.ndim - 1)), z.shape[:-1] + (1,)), -1)[..., 0]


def drops(m, key="occ64", c=None):
    """Importance maps: drop of log p(class c; default = predicted) per region, [n, regions]."""
    c = m["full"].argmax(-1) if c is None else c
    base = lp(m["full"], c)
    return base.reshape((-1,) + (1,) * (m[key].ndim - 2)) - lp(m[key], c)


# ---------------------------------------------------------------- curves
def cmd_curves(a):
    model, cfg, _, ds = ctx(a)
    tag = Path(a.run).name
    maps = {t: load_maps(a.out, "test", t, ["full", "occ64", "wins", "radius", "size", "potential", "curvature"])
            for t in [Path(r).name for r in a.runs]}
    me = maps[tag]
    ids = [it[0] for it in ds.items]
    for t, m in maps.items():
        if list(m["ids"]) != ids:
            sys.exit(f"!! {t}: maps and dataset list different surfaces")
    c = me["full"].argmax(-1)
    z = lambda d: (d - np.nanmean(d, 1, keepdims=True)) / (np.nanstd(d, 1, keepdims=True) + 1e-12)
    others = [z(drops(m, c=c)) for t, m in maps.items() if t != tag]
    score = {"own": drops(me, c=c), "other": np.mean(others, 0) if others else drops(me, c=c),
             **{k: me[k].astype(np.float64) for k in ("wins", "radius", "size", "potential", "curvature")}}
    score["own_rev"] = -score["own"]
    out = Path(a.out) / "curves"
    out.mkdir(parents=True, exist_ok=True)
    n = len(ds)
    res = {k: np.full((n, len(ORDERS), len(FRACS)), np.nan, np.float32) for k in ("del_lp", "ins_lp", "frac")}
    same = {k: np.zeros((n, len(ORDERS), len(FRACS)), bool) for k in ("del_same", "ins_same")}
    t0 = time.time()
    for i, (gid, gn, gp, _, _) in enumerate(loader(ds, {}, range(n), a.workers)):
        s = K.Surface(gn, gp, a.device)
        size = np.bincount(s.pid.cpu().numpy(), minlength=s.P)
        rng = np.random.default_rng(100 + i)
        G = np.zeros((len(ORDERS), len(FRACS), s.P), bool)
        for o, name in enumerate(ORDERS):
            order = rng.permutation(s.P) if name.startswith("rand") else np.argsort(-score[name][i, :s.P], kind="stable")
            cum = np.cumsum(size[order]) / s.N
            for j, f in enumerate(FRACS):
                m = min(max(int(np.argmin(np.abs(cum - f))) + 1, 1), s.P - 1)
                G[o, j, order[:m]] = True
                res["frac"][i, o, j] = cum[m - 1]
        g = torch.from_numpy(G.reshape(-1, s.P)).to(a.device)
        lo = K.forward_chunks(model, s, s.patch_masks(torch.cat([g, ~g])), chunk=64).cpu().numpy()
        l = lp(lo[None], np.array([c[i]]))[0].reshape(2, len(ORDERS), len(FRACS))
        res["del_lp"][i], res["ins_lp"][i] = l
        k = (lo.argmax(-1) == c[i]).reshape(2, len(ORDERS), len(FRACS))
        same["del_same"][i], same["ins_same"][i] = k
        if (i + 1) % 250 == 0:
            print(f"  curves {i + 1}/{n}  {(time.time() - t0) / 60:.1f} min", flush=True)
    np.savez(out / f"{tag}.npz", ids=np.array(ids), base=lp(me["full"], c), pred=c, y=me["y"], **res, **same)
    print(f"curves {tag}: done in {(time.time() - t0) / 60:.1f} min")


# ---------------------------------------------------------------- report
def clusters(ids, test_meta, entities):
    """Distinct-protein label per test surface (UniProt if step 2's metadata exists, else PDB entry + entity),
    and whether its PDB entry also occurs in training."""
    if not test_meta or not Path(test_meta).exists():
        return np.array(ids), np.zeros(len(ids), bool), "surface"
    names = K.test_names(test_meta)
    ent = json.load(open(entities)) if entities and Path(entities).exists() else {}
    tr = {K.parse_name(k)[0] for k in K.labels_of("train")}
    lab, seen = [], []
    for i in ids:
        p, e, *_ = K.parse_name(names[str(i)])
        u = (ent.get(f"{p}_{e}") or {}).get("uniprot") or []
        lab.append(u[0] if u else f"{p}_{e}")
        seen.append(p in tr)
    return np.array(lab), np.array(seen), "UniProt protein" if ent else "PDB entity"


def cmd_report(a):
    tags = [Path(r).name for r in a.runs]
    M = {t: load_maps(a.out, "test", t) for t in tags}
    R = {t: dict(np.load(Path(a.out) / "curves" / f"{t}.npz")) for t in tags}
    ids, y = M[tags[0]]["ids"], M[tags[0]]["y"]
    clu, seen, what = clusters([str(i) for i in ids], a.test_meta, a.entities)
    oi = {o: i for i, o in enumerate(ORDERS)}
    J, L = {"n_surfaces": len(ids), "n_clusters": int(len(set(clu))), "cluster": what, "runs": tags}, []
    w = L.append
    w("# Step 1: which patches drive the prediction?\n")
    w(f"{len(ids)} test surfaces, {len(tags)} seeds. CIs: 95 %, bootstrap over {len(set(clu))} distinct proteins ({what}).\n")

    def stat(x, sub):
        return K.cluster_bootstrap(np.asarray(x, float)[sub], clu[sub])
    fmt = lambda s: f"{s[0]:+.3f} [{s[1]:+.3f}, {s[2]:+.3f}]"
    everyone = np.ones(len(ids), bool)
    subsets = {"all": everyone}
    if a.test_meta and (~seen).any() and seen.any():
        subsets["unseen PDB entry"] = ~seen
    right = np.mean([M[t]["full"].argmax(-1) == y for t in tags], 0) > 0.5
    subsets["correct"], subsets["wrong"] = right, ~right
    subsets = {k: v for k, v in subsets.items() if v.sum() >= 5}

    # --- deletion / insertion
    dele = {o: np.mean([(R[t]["base"][:, None] - R[t]["del_lp"][:, oi[o]]).mean(1) for t in tags], 0) for o in ORDERS}
    inse = {o: np.mean([(R[t]["base"][:, None] - R[t]["ins_lp"][:, oi[o]]).mean(1) for t in tags], 0) for o in ORDERS}
    rnd = lambda d: np.mean([d[f"rand{i}"] for i in range(3)], 0)
    w("## Faithfulness\n")
    w("Deletion AOPC = mean drop of log p(predicted class) while removing the top-ranked 5-70 % of the surface "
      "(higher = the ranking finds the patches that matter). Difference to random removal of the same area:\n")
    w("| Ranking | " + " | ".join(subsets) + " |")
    w("|---|" + "---|" * len(subsets))
    J["deletion_minus_random"] = {}
    for o in ["own", "other", "wins", "radius", "size", "potential", "curvature", "own_rev"]:
        st = {k: stat(dele[o] - rnd(dele), v) for k, v in subsets.items()}
        J["deletion_minus_random"][o] = st
        w(f"| {o} | " + " | ".join(fmt(s) for s in st.values()) + " |")
    w(f"\nRandom removal itself costs {stat(rnd(dele), everyone)[0]:.3f}. `other` = ranking from the other seeds "
      "(never saw this network); `own_rev` = least important first.\n")
    J["insertion_random_minus_x"] = {o: stat(rnd(inse) - inse[o], everyone) for o in ("own", "other")}
    w("Keeping only the top-ranked patches instead (positive = keeps the prediction better than random patches): "
      + ", ".join(f"{o} {fmt(s)}" for o, s in J["insertion_random_minus_x"].items()) + "\n")
    w("Surfaces (%) whose prediction changes after removing / survives when keeping only a fraction of the surface:\n")
    w("| Surface fraction | " + " | ".join(f"{int(f * 100)} %" for f in FRACS) + " |")
    w("|---|" + "---|" * len(FRACS))
    J["fracs"], J["flip"] = FRACS, {}
    for lab, key, inv, o in (("removed, top-ranked (other seeds)", "del_same", True, "other"), ("removed, random", "del_same", True, "rand0"),
                             ("kept, top-ranked (other seeds)", "ins_same", False, "other"), ("kept, random", "ins_same", False, "rand0")):
        v = np.mean([R[t][key][:, oi[o]] for t in tags], 0).mean(0)
        v = 1 - v if inv else v
        J["flip"][lab] = v.tolist()
        w(f"| {lab} | " + " | ".join(f"{100 * x:.0f}" for x in v) + " |")
    # --- shortcuts
    J["other_minus_shortcut"] = {o: stat(dele["other"] - dele[o], everyone) for o in ("radius", "size", "potential", "curvature", "wins")}
    w("\nOther-seed ranking minus simple rankings: " + "; ".join(f"{o} {fmt(s)}" for o, s in J["other_minus_shortcut"].items()) + "\n")

    # --- stability
    D = {t: drops(M[t]) for t in tags}
    pred = {t: M[t]["full"].argmax(-1) for t in tags}
    w("## Stability and sanity\n")
    pairs = [(p, q) for i, p in enumerate(tags) for q in tags[i + 1:]]
    rho = {f"{p} vs {q}": np.array([K.spearman(D[p][i], D[q][i]) if pred[p][i] == pred[q][i] else np.nan
                                    for i in range(len(ids))]) for p, q in pairs}
    med = lambda v: float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")
    J["seed_spearman"] = {k: med(v) for k, v in rho.items()}
    for k, v in rho.items():
        w(f"- seed agreement {k}: median Spearman {med(v):.3f} (quartiles {np.nanpercentile(v, 25):.3f}-{np.nanpercentile(v, 75):.3f}, "
          f"{int(np.isfinite(v).sum())} surfaces with the same predicted class)")
    unt = Path(a.out) / "maps" / "test" / f"{tags[0]}_untrained"
    if unt.is_dir():
        U = drops(load_maps(a.out, "test", unt.name, ["full", "occ64"]))
        v = np.array([K.spearman(D[tags[0]][i], U[i]) for i in range(len(ids))])
        J["untrained_spearman"] = med(v)
        w(f"- untrained network vs {tags[0]}: median Spearman {med(v):.3f}")
    J["descriptor_spearman"] = {}
    for k in ("radius", "size", "potential", "curvature", "wins"):
        v = np.nanmedian([[K.spearman(D[t][i], M[t][k][i]) for i in range(len(ids))] for t in tags])
        J["descriptor_spearman"][k] = float(v)
    w("- correlation of the maps with simple descriptors: " + ", ".join(f"{k} {v:+.2f}" for k, v in J["descriptor_spearman"].items()))

    # --- locality across occluder scales
    w("\n## Local or global? (multi-scale occlusion)\n")
    J["scale"] = {}
    for key, name in (("occ16", "k=16"), ("occ64", "k=64"), ("ring64", "k=64 + neighbours"), ("occ256", "k=256")):
        if key not in M[tags[0]]:
            continue
        top, best = [], []
        for t in tags:
            d = np.where(np.isnan(x := drops(M[t], key)), 0, x)
            pos = np.sort(np.clip(d, 0, None), 1)[:, ::-1]
            m = max(1, int(round(0.1 * d.shape[1])))
            top.append(pos[:, :m].sum(1) / np.maximum(pos.sum(1), 1e-9))
            best.append((M[t][key].argmax(-1) != pred[t][:, None])[..., :].any(1) if key != "x" else None)
        J["scale"][name] = {"top10pct_share": float(np.mean(top)), "one_region_flips": float(np.mean(best))}
        w(f"- occluder {name}: the top 10 % of regions carry {100 * np.mean(top):.0f} % of the total positive drop; "
          f"cutting some single region flips the prediction for {100 * np.mean(best):.0f} % of the surfaces")

    # --- features
    w("\n## Which input features?\n")
    w("Mean drop of log p(predicted class) when a feature group is replaced everywhere by its training mean "
      "(coordinates and normals still shape the graph):\n")
    J["feature"] = {}
    for j, g in enumerate(K.FEATURE_GROUPS):
        v = np.mean([drops(M[t], "feat")[:, j] for t in tags], 0)
        J["feature"][g] = stat(v, everyone)
        w(f"- {g}: {fmt(J['feature'][g])}")

    # --- gates
    ver = [json.load(open(Path(a.out) / "verify" / f"{t}.json")) for t in tags]
    g = {"G1 reproduction": all(v["ok"] for v in ver),
         "G2 faithfulness": all(J["deletion_minus_random"][o]["all"][1] > 0 for o in ("own", "other")),
         "G3 not a shortcut": all(J["other_minus_shortcut"][o][1] > 0 for o in ("radius", "size", "potential", "curvature")),
         "G4 stability": bool(J["seed_spearman"]) and min(J["seed_spearman"].values()) >= 0.5
         and min(J["seed_spearman"].values()) > J.get("untrained_spearman", -1)}
    J["gates"] = {k: bool(v) for k, v in g.items()}
    w("\n## Gates\n")
    for k, v in g.items():
        w(f"- {k}: {'PASS' if v else 'FAIL'}")
    od = Path(a.out) / "step1_report"
    od.mkdir(parents=True, exist_ok=True)
    (od / "summary.md").write_text("\n".join(L) + "\n")
    json.dump(J, open(od / "summary.json", "w"), indent=1, default=float)
    # consensus importance (mean over seeds of per-surface z-scores), used by steps 2-3
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["verify", "maps", "curves", "report"])
    ap.add_argument("--run", help="run directory (maps, curves)")
    ap.add_argument("--runs", nargs="+", default=[], help="run directories of all seeds")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", choices=["test", "train"], default="test")
    ap.add_argument("--labels", default=str(K.FINAL))
    ap.add_argument("--data-root", help="where the graph / patch folders are (default: paths recorded in the run)")
    ap.add_argument("--test-meta", help="CSV anonymous test id -> original name")
    ap.add_argument("--entities", help="entities.json of fetch_pdb.py")
    ap.add_argument("--random-init", action="store_true", help="maps of an untrained network (sanity check)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    {"verify": cmd_verify, "maps": cmd_maps, "curves": cmd_curves, "report": cmd_report}[a.what](a)


if __name__ == "__main__":
    main()
