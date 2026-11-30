#!/usr/bin/env python3
"""Step 2: what do the proteins of a class have in common?

  dict    surface dictionary: k-means words on the LOCAL patch embeddings (before the patch GNN) of the selected
          training surfaces; per class: frequent words (common), frequent + specific + important words (signature).
          Frequencies count each distinct protein once. Everything is learned on training surfaces.
  delete  causal check on test surfaces: cut the patches of the signature words vs as many random patches of
          similar size vs the patches of common-but-unspecific words; also in the networks of the other seeds
  match   patch-to-patch matching of every selected surface to the reference surface (medoid) of its class:
          fused Gromov-Wasserstein (embedding similarity + geodesic distances between patches), then 1-1 assignment
  report  summary.md / summary.json, class_signatures.csv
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
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as K  # noqa: E402
import step1 as S1  # noqa: E402

KEYS = ["full", "occ64", "ph0", "cen", "size", "radius"]


def selection(pdb):
    return list(csv.DictReader(open(Path(pdb) / "selection.csv")))


def importance(a, split, ids):
    """Mean over the seeds of the per-surface z-score of the drop of log p(TRUE class)."""
    zs = []
    for r in a.runs:
        m = S1.load_maps(a.out, split, Path(r).name, ["full", "occ64"])
        if list(m["ids"]) != list(ids):
            raise SystemExit("!! maps of the seeds list different surfaces")
        d = S1.drops(m, c=m["y"])
        zs.append((d - np.nanmean(d, 1, keepdims=True)) / (np.nanstd(d, 1, keepdims=True) + 1e-9))
    return np.mean(zs, 0)


def pct_rank(x):
    """Per-row percentile rank in [0, 1], NaN kept."""
    o = np.full(x.shape, np.nan)
    for i, r in enumerate(x):
        ok = np.isfinite(r)
        if ok.sum() > 1:
            o[i, ok] = np.argsort(np.argsort(r[ok])) / (ok.sum() - 1)
    return o


# ------------------------------------------------------------- dictionary
class Space:
    """Standardise -> PCA -> unit length, fitted on training patches."""

    def __init__(self, X, dim):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        w, V = np.linalg.eigh(Z.T @ Z / len(Z))
        self.V = V[:, ::-1][:, :dim]

    def __call__(self, X):
        Y = ((X - self.mu) / self.sd) @ self.V
        return (Y / (np.linalg.norm(Y, axis=-1, keepdims=True) + 1e-9)).astype(np.float32)


def skmeans(X, k, iters=40, seed=0):
    """Spherical k-means (cosine), k-means++-like start."""
    g = torch.Generator().manual_seed(seed)
    X = torch.from_numpy(X)
    C = [X[int(torch.randint(len(X), (1,), generator=g))]]
    best = X @ C[0]
    for _ in range(k - 1):
        p = (1 - best).clamp(min=0) + 1e-9
        C.append(X[int(torch.multinomial(p[:2 ** 24], 1, generator=g))])
        best = torch.maximum(best, X @ C[-1])
    C = torch.stack(C)
    for _ in range(iters):
        lab = torch.cat([(x @ C.T).argmax(1) for x in X.split(65536)])
        N = torch.zeros_like(C).index_add_(0, lab, X)
        empty = N.norm(dim=1) < 1e-6
        N[empty] = C[empty]
        C = N / N.norm(dim=1, keepdim=True)
    return C.numpy()


def assign(space, C, ph0):
    """Word of every patch, -1 where the patch does not exist."""
    out = np.full(ph0.shape[:2], -1)
    for i, e in enumerate(ph0):
        ok = np.isfinite(e[:, 0])
        out[i, ok] = (space(e[ok].astype(np.float64)) @ C.T).argmax(1)
    return out


def class_freq(pres, y, prot, classes):
    """Protein-weighted frequency of every word in every class: mean over proteins of the mean over copies."""
    F = np.zeros((len(classes), pres.shape[1]))
    for j, c in enumerate(classes):
        ps = [pres[(y == c) & (prot == p)].mean(0) for p in np.unique(prot[y == c])]
        F[j] = np.mean(ps, 0) if ps else 0
    return F


def auroc(pos, neg):
    from scipy.stats import rankdata
    if not len(pos) or not len(neg):
        return float("nan")
    r = rankdata(np.r_[pos, neg])
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def cmd_dict(a):
    sel = selection(a.pdb)
    prot_of = {(s["split"], s["id"]): s["protein"] for s in sel}
    res = {}
    for run in a.runs:
        tag = Path(run).name
        tr, te = (S1.load_maps(a.out, sp, tag, KEYS) for sp in ("train", "test"))
        rows = np.array([i for i, g in enumerate(tr["ids"]) if ("train", str(g)) in prot_of])
        if len(rows) < 10:
            raise SystemExit("!! the selected training surfaces have no maps")
        E = tr["ph0"][rows]
        X = E[np.isfinite(E[..., 0])].astype(np.float64)
        space = Space(X, min(a.dim, X.shape[1]))
        C = skmeans(space(X), a.words)
        w_tr, w_te = assign(space, C, E), assign(space, C, te["ph0"])
        pres = lambda w: np.stack([np.isin(np.arange(a.words), r) for r in w]).astype(float)
        y = tr["y"][rows]
        prot = np.array([prot_of["train", str(tr["ids"][i])] for i in rows])
        classes = np.unique(tr["y"])
        F = class_freq(pres(w_tr), y, prot, classes)
        imp = pct_rank(importance(a, "train", tr["ids"])[rows])
        I = np.full_like(F, np.nan)                                   # mean importance percentile of word w in class c
        for j, c in enumerate(classes):
            ww, ii = w_tr[y == c].ravel(), imp[y == c].ravel()
            ok = (ww >= 0) & np.isfinite(ii)
            n = np.bincount(ww[ok], minlength=a.words)
            s = np.bincount(ww[ok], ii[ok], minlength=a.words)
            I[j, n > 0] = s[n > 0] / n[n > 0]
        tot = F.sum(0)
        other = (tot - F) / max(len(classes) - 1, 1)
        spec = F / (F + other + 1e-9)
        sig, com = {}, {}
        for j, c in enumerate(classes):
            ok = np.where((F[j] >= 0.6) & (spec[j] >= 0.75) & (np.nan_to_num(I[j]) >= 0.6))[0]
            sig[int(c)] = ok[np.argsort(-(F[j] * spec[j] * I[j])[ok])][:5].tolist()
            ok = np.where((F[j] >= 0.6) & (spec[j] < 0.75))[0]
            com[int(c)] = ok[np.argsort(-F[j][ok])][:5].tolist()
        # held-out checks on the test surfaces
        P, yt = pres(w_te), te["y"]
        au = {int(c): auroc(P[yt == c][:, sig[int(c)]].sum(1), P[yt != c][:, sig[int(c)]].sum(1))
              for c in classes if sig[int(c)] and (yt == c).any()}
        L1, L0 = np.log(F * 0.96 + 0.02), np.log(1 - (F * 0.96 + 0.02))
        bow = classes[(P @ L1.T + (1 - P) @ L0.T).argmax(1)]
        au_rand = [auroc(P[yt == c][:, com[c]].sum(1), P[yt != c][:, com[c]].sum(1)) for c in au if com[c]]
        res[tag] = {"words": a.words, "classes_with_signature": sum(bool(v) for v in sig.values()), "n_classes": len(classes),
                    "n_signature_words": float(np.mean([len(v) for v in sig.values()])),
                    "n_common_words": float(np.mean([len(v) for v in com.values()])),
                    "auroc_signature_test": float(np.nanmean(list(au.values()))) if au else float("nan"),
                    "auroc_common_words": float(np.nanmean(au_rand)) if au_rand else float("nan"),
                    "bag_of_words_test_accuracy": float((bow == yt).mean()),
                    "network_test_accuracy": float((te["full"].argmax(-1) == yt).mean())}
        od = Path(a.out) / "dict"
        od.mkdir(parents=True, exist_ok=True)
        np.savez(od / f"{tag}.npz", C=C, mu=space.mu, sd=space.sd, V=space.V, w_te=w_te, classes=classes, F=F, spec=spec, I=I)
        json.dump({"signature": sig, "common": com, "auroc": au, **res[tag]}, open(od / f"{tag}.json", "w"), indent=1, default=float)
        print(tag, res[tag], flush=True)


# ------------------------------------------------------------- causal check
def cmd_delete(a):
    """Network of `--run`; words learned with the embeddings of every seed of --runs (own and other seeds)."""
    model, cfg, _, ds = S1.ctx(a)
    tag = Path(a.run).name
    D = {Path(r).name: (json.load(open(Path(a.out) / "dict" / f"{Path(r).name}.json")),
                        np.load(Path(a.out) / "dict" / f"{Path(r).name}.npz")["w_te"]) for r in a.runs}
    n = len(ds)
    kinds = [(t, k) for t in D for k in ("signature", "common")]
    out = {f"{t}|{k}": np.full((n, 3), np.nan, np.float32) for t, k in kinds}     # drop words, drop random, area fraction
    for i, (gid, gn, gp, y, _) in enumerate(S1.loader(ds, {}, range(n), a.workers)):
        s = K.Surface(gn, gp, a.device)
        size = np.bincount(s.pid.cpu().numpy(), minlength=s.P)
        rng = np.random.default_rng(i)
        G, where = [np.zeros(s.P, bool)], []
        for t, k in kinds:
            words = D[t][0][k].get(str(y), [])
            hit = np.isin(D[t][1][i][:s.P], words)
            if not words or not hit.any() or hit.all():
                continue
            target, reps = size[hit].sum(), []
            for _ in range(3):                                   # random patches until the same area is removed
                o = rng.permutation(s.P)
                m = int(np.argmin(np.abs(np.cumsum(size[o]) - target))) + 1
                r = np.zeros(s.P, bool)
                r[o[:min(m, s.P - 1)]] = True
                reps.append(r)
            where.append((f"{t}|{k}", len(G), target / s.N))
            G += [hit] + reps
        z = K.forward_chunks(model, s, s.patch_masks(torch.from_numpy(np.array(G)).to(a.device)))
        l = K.logprob(z, y).cpu().numpy()
        for key, j, area in where:
            out[key][i] = l[0] - l[j], l[0] - l[j + 1:j + 4].mean(), area
    od = Path(a.out) / "delete"
    od.mkdir(parents=True, exist_ok=True)
    np.savez(od / f"{tag}.npz", ids=np.array([it[0] for it in ds.items]), **out)
    print(f"delete {tag}: done")


# ------------------------------------------------------------- matching
def patch_geodesics(sidecar, cen):
    ei = sidecar["patch_edge_index"].numpy()
    w = np.linalg.norm(cen[ei[0]] - cen[ei[1]], axis=1) + 1e-6
    P = len(cen)
    d = shortest_path(csr_matrix((w, (ei[0], ei[1])), shape=(P, P)), method="D", directed=False)
    bad = ~np.isfinite(d)
    if bad.any():                                                # separate pieces: straight-line distance
        d[bad] = np.linalg.norm(cen[:, None] - cen[None], axis=-1)[bad]
    return d


def fgw_match(Ea, Eb, Da, Db, alpha, eps=0.02, iters=30, inner=20):
    """Entropic fused Gromov-Wasserstein + 1-1 assignment. alpha = weight of the embeddings (1 = embeddings
    only, 0 = geodesic distances only). Returns for each patch of a its patch of b (-1 = none)."""
    M = (1 - Ea @ Eb.T).astype(np.float64)
    M = M / (M.mean() + 1e-9)
    A, B = Da / (Da.mean() + 1e-9), Db / (Db.mean() + 1e-9)
    p, q = np.full(len(A), 1 / len(A)), np.full(len(B), 1 / len(B))
    const = (A ** 2 @ p)[:, None] + (B ** 2 @ q)[None, :]
    T = np.outer(p, q)
    f, g = np.zeros(len(p)), np.zeros(len(q))
    lse = lambda x, ax: (m := x.max(ax, keepdims=True)).squeeze(ax) + np.log(np.exp(x - m).sum(ax))
    best = None
    for start in ([T] if alpha == 0 else [T, None]):
        if start is None:                                        # second start: the embedding-only plan
            X = np.exp(-M / 0.05)
            T = X / X.sum()
        for it in range(iters if alpha < 1 else 1):
            L = alpha * M + (1 - alpha) * (const - 2 * A @ T @ B.T)
            L = L - L.min()
            e = max(eps, 0.2 * 0.8 ** it) * max(L.mean(), 1e-9)
            f[:], g[:] = 0, 0
            for _ in range(inner):
                f = np.log(p) - lse(-L / e + g[None, :], 1)
                g = np.log(q) - lse(-L / e + f[:, None], 0)
            T = np.exp(-L / e + f[:, None] + g[None, :])
        cost = float((T * (alpha * M + (1 - alpha) * (const - 2 * A @ T @ B.T))).sum())
        if best is None or cost < best[0]:
            best = (cost, T.copy())
    cost, T = best
    r, c = linear_sum_assignment(-T)
    m = np.full(len(A), -1)
    m[r] = c
    return m, cost


_W = {}


def _init(store):
    _W.update(store)


def _match_job(job):
    x, r, kind = job
    e, d = _W["E"], _W["D"]
    out = {al: fgw_match(e[r], e[x], d[r], d[x], al) for al in ((0.5,) if kind == "null" else (0.5, 1.0, 0.0))}
    return x, r, kind, {al: v[0] for al, v in out.items()}, out[0.5][1]


def cmd_match(a):
    from concurrent.futures import ProcessPoolExecutor
    torch.set_num_threads(1)
    sel = selection(a.pdb)
    run = Path(a.runs[0])
    z = np.load(Path(a.out) / "dict" / f"{run.name}.npz")
    space = Space.__new__(Space)
    space.mu, space.sd, space.V = z["mu"], z["sd"], z["V"]
    cfg = json.load(open(run / "final_results.json"))["config"]
    adir = Path(a.data_root) / Path(cfg["assign_dir"]).name if a.data_root else Path(cfg["assign_dir"])
    M = {sp: S1.load_maps(a.out, sp, run.name, ["ph0", "cen"]) for sp in ("train", "test")}
    pos = {(sp, str(g)): i for sp in M for i, g in enumerate(M[sp]["ids"])}
    E, D, info = {}, {}, {}
    for s in sel:
        key = (s["split"], s["id"])
        if key not in pos:
            continue
        i = pos[key]
        e = M[s["split"]]["ph0"][i]
        ok = np.isfinite(e[:, 0])
        E[key] = space(e[ok].astype(np.float64))
        side = torch.load(adir / f"{s['split']}_set" / f"{s['id']}.pt", map_location="cpu", weights_only=False)
        D[key] = patch_geodesics(side, M[s["split"]]["cen"][i][ok])
        info[key] = (int(s["class_id"]), s["protein"])
    by = defaultdict(list)
    for k, (c, _) in info.items():
        if k[0] == "train":
            by[c].append(k)
    ref = {}
    for c, ks in by.items():                                     # medoid of the mean embeddings
        m = np.stack([E[k].mean(0) for k in ks])
        m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
        ref[c] = ks[int((m @ m.T).sum(1).argmax())]
    rng = np.random.default_rng(0)
    jobs = []
    for k, (c, _) in info.items():
        if c in ref and k != ref[c]:
            jobs.append((k, ref[c], "same"))
        others = [x for x in ref if x != c]
        if others and rng.random() < 0.3:
            jobs.append((k, ref[others[rng.integers(len(others))]], "null"))
    print(f"match: {len(info)} surfaces, {len(ref)} classes, {len(jobs)} pairs", flush=True)
    t0, rows = time.time(), []
    with ProcessPoolExecutor(max(1, a.workers), initializer=_init, initargs=({"E": E, "D": D},)) as ex:
        for n, r in enumerate(ex.map(_match_job, jobs, chunksize=8), 1):
            rows.append(r)
            if n % 500 == 0:
                print(f"  {n}/{len(jobs)}  {(time.time() - t0) / 60:.1f} min", flush=True)
    padm = lambda m: np.r_[m, np.full(64 - len(m), -1)].astype(np.int16)
    sim = [float(np.mean([E[r][i] @ E[x][j] for i, j in enumerate(m[0.5]) if j >= 0])) for x, r, _, m, _ in rows]
    np.savez(Path(a.out) / "matches.npz", x_split=[r[0][0] for r in rows], x=[r[0][1] for r in rows], ref=[r[1][1] for r in rows],
             kind=[r[2] for r in rows], cost=[r[4] for r in rows], sim=sim, cls=[info[r[0]][0] for r in rows],
             protein=[info[r[0]][1] for r in rows], ref_protein=[info[r[1]][1] for r in rows],
             m_fused=[padm(r[3][0.5]) for r in rows],
             m_emb=[padm(r[3].get(1.0, np.array([], int))) for r in rows], m_geo=[padm(r[3].get(0.0, np.array([], int))) for r in rows])
    print(f"match: {len(rows)} pairs in {(time.time() - t0) / 60:.1f} min")


# ------------------------------------------------------------- report
def cmd_report(a):
    names = {r["class_id"]: r["top_names"] for r in csv.DictReader(open(Path(a.pdb) / "class_names.csv"))}
    tags = [Path(r).name for r in a.runs]
    D = {t: json.load(open(Path(a.out) / "dict" / f"{t}.json")) for t in tags}
    J, L = {"dict": {t: {k: v for k, v in D[t].items() if k not in ("signature", "common", "auroc")} for t in tags}}, []
    w = L.append
    w("# Step 2: what do the proteins of a class have in common?\n")
    sel = selection(a.pdb)
    nprot = defaultdict(set)
    for s in sel:
        nprot[s["class_id"]].add(s["protein"])
    w(f"{len(sel)} selected surfaces, {len({s['protein'] for s in sel})} distinct proteins (UniProt); "
      f"{sum(len(v) == 1 for v in nprot.values())} of {len(nprot)} classes contain a single protein, so 'common' there means "
      "common to its structures, not to several proteins.\n")
    w("## Surface words (learned on training surfaces, checked on test surfaces)\n")
    w("| Seed | Classes with a signature | Signature words / class | Common words / class | AUROC of the signature (test) | AUROC of common, unspecific words | Bag-of-words accuracy | Network accuracy |")
    w("|---|---|---|---|---|---|---|---|")
    for t in tags:
        d = D[t]
        w(f"| {t[-2:]} | {d['classes_with_signature']}/{d['n_classes']} | {d['n_signature_words']:.1f} | {d['n_common_words']:.1f} | "
          f"{d['auroc_signature_test']:.3f} | {d['auroc_common_words']:.3f} | {d['bag_of_words_test_accuracy']:.3f} | {d['network_test_accuracy']:.3f} |")
    # causal check
    w("\n## Causal check: cutting the patches of the words (test surfaces)\n")
    w("Drop of log p(true class), minus the drop for random patches of the same area. 'other seeds' = words learned with another network.\n")
    w("| Words | from | extra drop [95 % CI] | area removed | proteins |")
    w("|---|---|---|---|---|")
    R = {t: dict(np.load(Path(a.out) / "delete" / f"{t}.npz")) for t in tags if (Path(a.out) / "delete" / f"{t}.npz").exists()}
    J["causal"] = {}
    if R:
        ids = [str(i) for i in next(iter(R.values()))["ids"]]
        clu, _, _ = S1.clusters(ids, Path(a.pdb) / "test_names.csv", Path(a.pdb) / "entities.json")
        for kind in ("signature", "common"):
            for lab, pick in (("same seed", lambda t, u: t == u), ("other seeds", lambda t, u: t != u)):
                X = [R[t][f"{u}|{kind}"] for t in R for u in tags if pick(t, u) and f"{u}|{kind}" in R[t]]
                if not X:
                    continue
                with np.errstate(all="ignore"):
                    X = np.nanmean(np.stack(X), 0)
                st = K.cluster_bootstrap(X[:, 0] - X[:, 1], clu)
                J["causal"][f"{kind} {lab}"] = st
                w(f"| {kind} | {lab} | {st[0]:+.3f} [{st[1]:+.3f}, {st[2]:+.3f}] | {100 * np.nanmean(X[:, 2]):.1f} % | {st[3]} |")
    # matching
    z = np.load(Path(a.out) / "matches.npz")
    imp = {}
    for sp in ("train", "test"):
        m = S1.load_maps(a.out, sp, tags[0], ["y"])
        I = importance(a, sp, m["ids"])
        imp.update({(sp, str(g)): I[i] for i, g in enumerate(m["ids"])})

    def transfer(m, i):
        x, r = imp[str(z["x_split"][i]), str(z["x"][i])], imp["train", str(z["ref"][i])]
        ok = m >= 0
        return K.spearman(r[:64][ok], x[m[ok]])
    rng = np.random.default_rng(0)
    same, null = np.where(z["kind"] == "same")[0], np.where(z["kind"] == "null")[0]
    w("\n## Matching patches between proteins\n")
    w("Does a patch that matters in one protein match a patch that matters in another? Spearman correlation of the "
      "importance of matched patches (reference surface of the class vs another surface):\n")
    w("| Pairs | correlation [95 % CI] | proteins | pairs |")
    w("|---|---|---|---|")
    J["transfer"] = {}
    diff = np.array([z["protein"][i] != z["ref_protein"][i] for i in range(len(z["x"]))])
    for lab, idx, key in (("same class, all", same, "m_fused"), ("same class, test surfaces only", same[z["x_split"][same] == "test"], "m_fused"),
                          ("same class, DIFFERENT protein", same[diff[same]], "m_fused"),
                          ("same class, embeddings only", same, "m_emb"), ("same class, geodesics only", same, "m_geo"),
                          ("another class (control)", null, "m_fused"), ("same class, shuffled matching (control)", same, None)):
        if not len(idx):
            continue
        v = []
        for i in idx:
            m = z[key or "m_fused"][i].copy() if key else z["m_fused"][i].copy()
            if key is None:
                ok = np.where(m >= 0)[0]
                m[ok] = m[rng.permutation(ok)]
            v.append(transfer(m, i))
        st = K.cluster_bootstrap(v, z["protein"][idx])
        J["transfer"][lab] = st
        w(f"| {lab} | {st[0]:+.3f} [{st[1]:+.3f}, {st[2]:+.3f}] | {st[3]} | {len(idx)} |")
    J["match_sim"] = {"same": float(z["sim"][same].mean()), "other": float(z["sim"][null].mean()) if len(null) else None}
    w(f"\nMean embedding similarity of matched patches: same class {J['match_sim']['same']:.3f}, "
      f"another class {J['match_sim']['other'] if J['match_sim']['other'] is None else round(J['match_sim']['other'], 3)}.\n")
    # consensus maps on the reference surfaces
    cons, seen = {}, defaultdict(list)
    zc = z["cls"]
    for i in same:
        seen[int(zc[i])].append(i)
    rows = []
    for c, idx in seen.items():
        r = str(z["ref"][idx[0]])
        acc, prot = [pct_rank(imp["train", r][None])[0]], [str(z["ref_protein"][idx[0]])]
        for i in idx:
            x = pct_rank(imp[str(z["x_split"][i]), str(z["x"][i])][None])[0]
            m = z["m_fused"][i]
            acc.append(np.where(m >= 0, x[np.clip(m, 0, None)], np.nan))
            prot.append(str(z["protein"][i]))
        acc, prot = np.stack(acc), np.array(prot)
        with np.errstate(all="ignore"):
            byp = np.stack([np.nanmean(acc[prot == p], 0) for p in np.unique(prot)])
            mean, core = np.nanmean(byp, 0), np.nanmean(acc >= 0.75, 0)
        cons[c] = dict(ref=r, mean=mean, core=core)
        # chance level: the same count after shuffling the importance of every surface independently
        sh = np.array([[rng.permutation(v) for v in acc[:, np.isfinite(acc[0])]] for _ in range(20)])
        with np.errstate(all="ignore"):
            chance = float((np.nanmean(sh >= 0.75, 1) >= 0.6).sum(1).mean())
        rows.append({"class_id": c, "name": names.get(str(c), "")[:70], "n_surfaces": len(acc), "n_proteins": len(set(prot)), "reference": r,
                     "core_patches": int((core >= 0.6).sum()), "core_by_chance": round(chance, 1), "signature_words": len(D[tags[0]]["signature"].get(str(c), [])),
                     "signature_auroc": round(D[tags[0]]["auroc"].get(str(c), float("nan")), 3)})
    od = Path(a.out) / "step2_report"
    od.mkdir(parents=True, exist_ok=True)
    np.savez(od / "consensus.npz", cls=list(cons), ref=[v["ref"] for v in cons.values()],
             mean=np.stack([v["mean"] for v in cons.values()]), core=np.stack([v["core"] for v in cons.values()]))
    rows.sort(key=lambda r: r["class_id"])
    with open(od / "class_signatures.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    w("## Classes\n")
    cp = np.array([r["core_patches"] for r in rows])
    ch = np.array([r["core_by_chance"] for r in rows])
    w(f"A core patch is among the 25 % most important patches in at least 60 % of the class's surfaces (after matching). "
      f"Chance level (importance shuffled): mean {ch.mean():.1f} per class; observed mean {cp.mean():.1f}. "
      f"Median {np.median(cp):.0f} core patches per class (quartiles {np.percentile(cp, 25):.0f}-{np.percentile(cp, 75):.0f}); "
      f"{int((cp > 0).sum())} of {len(cp)} classes have at least one. Details: class_signatures.csv.\n")
    J["core_patches_mean"], J["core_by_chance_mean"] = float(cp.mean()), float(ch.mean())
    (od / "summary.md").write_text("\n".join(L) + "\n")
    json.dump(J, open(od / "summary.json", "w"), indent=1, default=float)
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["dict", "delete", "match", "report"])
    ap.add_argument("--run")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pdb", required=True, help="output folder of fetch_pdb.py")
    ap.add_argument("--labels", default=str(K.FINAL))
    ap.add_argument("--data-root")
    ap.add_argument("--words", type=int, default=256)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--force", action="store_true", help="run even if the step 1 gates failed")
    a = ap.parse_args()
    gates = Path(a.out) / "step1_report" / "summary.json"
    if a.what == "dict" and not a.force:
        g = json.load(open(gates))["gates"] if gates.exists() else {}
        bad = [k for k in ("G1 reproduction", "G2 faithfulness", "G4 stability") if not g.get(k)]
        if bad:
            sys.exit(f"!! step 1 gates not passed: {bad}. The maps are not trustworthy enough for steps 2-3 (--force overrides).")
    {"dict": cmd_dict, "delete": cmd_delete, "match": cmd_match, "report": cmd_report}[a.what](a)


if __name__ == "__main__":
    main()
