#!/usr/bin/env python3
"""Step 3: do the important patches mean something biologically?

  map     put every selected surface back on its PDB atoms and give each graph node a residue.
          The organisers' meshes are the chain minus its atom centroid; the FINAL release also rotates them
          (rotation recovered from the unrotated paper graphs, shared vertices). Gate: median distance
          vertex-atom <= 2.6 A and 95th percentile <= 4 A, otherwise the surface is dropped.
  test    T1 function      importance vs contact with nucleic acid / protein / ligand (same PDB asymmetric unit)
          T2 conservation  importance vs sequence conservation among homologous proteins of the benchmark
          T3 differences   'why class a and not its sibling b' map vs the residues that differ between a and b
                           (substitutions AND residues resolved in only one of them)
          T4 matching      do matched patches of step 2 carry aligned residues?
          Null for T1-T3: spin test (the map is rotated on the surface, keeping its spatial smoothness).
  report  summary.md / summary.json + ChimeraX attribute files of example surfaces
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "shrec25_rebuild"))
import common as K  # noqa: E402
import step1 as S1  # noqa: E402
import step2 as S2  # noqa: E402
import compare_rotated as CR  # noqa: E402  (core, imported read-only)

AA = "ACDEFGHIKLMNPQRSTVWY"
N_SPIN = 200


# ------------------------------------------------------------- registration
def register(node_xyz, st):
    """Vertices (unrotated release frame) vs chain atoms: which atom set was used for the centring?
    Returns (median, p95, residue of every vertex, distance)."""
    best = None
    keep = [st["heavy"], st["heavy"] & st["main"], st["heavy"] & st["main"] & st["atom"], st["main"], st["main"] & st["atom"],
            np.ones(len(st["seq"]), bool)]
    H = st["xyz"][st["heavy"]].astype(np.float64)
    tree, res = cKDTree(H), st["seq"][st["heavy"]]
    cens = [st["xyz"][k].astype(np.float64).mean(0) for k in keep if k.sum() >= 10] + [np.zeros(3)]   # 0 = deposited frame
    for cen in cens:
        for _ in range(8):                                       # the centre as it is, then refined (a few tenths of A)
            d, j = tree.query(node_xyz + cen)
            r = (float(np.median(d)), float(np.percentile(d, 95)), res[j], d, cen)
            if best is None or r[0] + r[1] < best[0] + best[1]:
                best = r
            if r[0] > 6:
                break
            cen = cen + np.clip((H[j] - (node_xyz + cen)).mean(0), -1, 1)
    return best


def map_one(job):
    s, gfile, pfile, sfile, unrot = job
    try:
        g = torch.load(gfile, map_location="cpu", weights_only=False)
        st = dict(np.load(sfile))
        xyz = g["xyz_raw"].double().numpy()
        if unrot:                                                # rotated release: turn the vertices back
            u = torch.load(unrot, map_location="cpu", weights_only=False)
            ia, ib = CR.match(u, g, 1e-4)
            if len(ia) < 20:
                return s, "fewer than 20 vertices shared with the unrotated graph", None
            A, B = u["xyz_raw"].double().numpy()[ia], xyz[ib]
            ca, cb = A.mean(0), B.mean(0)
            R, resid = CR.kabsch(A - ca, B - cb)
            if resid > 0.05:
                return s, f"rotation residual {resid:.3f} A", None
            xyz = (xyz - cb) @ R + ca
        med, p95, res, d, cen = register(xyz, st)
        if med > 2.6 or p95 > 4.0:
            return s, f"poor fit: median {med:.2f} A, p95 {p95:.2f} A", None
        pid = torch.load(pfile, map_location="cpu", weights_only=False)["patch_ids"].numpy()
        contact = np.zeros((len(res), 3), bool)
        ok = np.isin(res, st["res"])
        contact[ok] = st["contact"][np.searchsorted(st["res"], res[ok])]
        return s, None, dict(res=res.astype(np.int32), pid=pid.astype(np.int16), contact=contact, observed=st["res"].astype(np.int32), auth=st["auth"].astype(np.int32),
                             med=np.float32(med), p95=np.float32(p95), xyz=xyz.astype(np.float32))
    except Exception as e:  # noqa: BLE001
        return s, f"{type(e).__name__}: {e}", None


def cmd_map(a):
    torch.set_num_threads(1)
    cfg = json.load(open(Path(a.runs[0]) / "final_results.json"))["config"]
    root = lambda p: Path(a.data_root) / Path(p).name if a.data_root else Path(p)
    gdir, adir = root(cfg["graph_dir"]), root(cfg["assign_dir"])
    unrot = Path(a.unrotated) if a.unrotated else None
    jobs, skipped = [], 0
    od = Path(a.out) / "residues"
    od.mkdir(parents=True, exist_ok=True)
    for s in S2.selection(a.pdb):
        f = f"{s['split']}_set/{s['id']}.pt"
        st = Path(a.pdb) / "structures" / f"{s['split']}_{s['id']}.npz"
        if not st.exists() or not (gdir / f).exists():
            skipped += 1
            continue
        jobs.append((s, gdir / f, adir / f, st, unrot / f if unrot else None))
    ok, bad = [], []
    with ProcessPoolExecutor(max(1, a.workers)) as ex:
        for s, err, r in ex.map(map_one, jobs, chunksize=8):
            if err:
                bad.append(f"{s['name']}: {err}")
            else:
                np.savez_compressed(od / f"{s['split']}_{s['id']}.npz", **r)
                ok.append(r["med"])
    (od / "failed.txt").write_text("\n".join(bad))
    print(f"map: {len(ok)} surfaces on their atoms (median vertex-atom distance {np.median(ok) if ok else float('nan'):.2f} A), "
          f"{len(bad)} rejected, {skipped} without structure or graph")
    for b in bad[:5]:
        print("   rejected:", b)
    if len(ok) < 0.7 * max(1, len(jobs)):
        sys.exit("!! fewer than 70 % of the surfaces could be registered: do not trust step 3")


# ------------------------------------------------------------- sequences
def blosum():
    order = "ARNDCQEGHILKMFPSTWYV"
    tri = [[4], [-1, 5], [-2, 0, 6], [-2, -2, 1, 6], [0, -3, -3, -3, 9], [-1, 1, 0, 0, -3, 5], [-1, 0, 0, 2, -4, 2, 5],
           [0, -2, 0, -1, -3, -2, -2, 6], [-2, 0, 1, -1, -3, 0, 0, -2, 8], [-1, -3, -3, -3, -1, -3, -3, -4, -3, 4],
           [-1, -2, -3, -4, -1, -2, -3, -4, -3, 2, 4], [-1, 2, 0, -1, -3, 1, 1, -2, -1, -3, -2, 5],
           [-1, -1, -2, -3, -1, 0, -2, -3, -2, 1, 2, -1, 5], [-2, -3, -3, -3, -2, -3, -3, -3, -1, 0, 0, -3, 0, 6],
           [-1, -2, -2, -1, -3, -1, -1, -2, -2, -3, -3, -1, -2, -4, 7], [1, -1, 1, 0, -1, 0, 0, 0, -1, -2, -2, 0, -1, -2, -1, 4],
           [0, -1, 0, -1, -1, -1, -1, -2, -2, -1, -1, -1, -1, -2, -1, 1, 5],
           [-3, -3, -4, -4, -2, -2, -3, -2, -2, -3, -2, -3, -1, 1, -4, -3, -2, 11],
           [-2, -2, -2, -3, -2, -1, -2, -3, 2, -1, -1, -2, -1, 3, -3, -2, -2, 2, 7],
           [0, -3, -3, -3, -1, -2, -2, -3, -3, 3, 1, -2, 1, -1, -2, -2, 0, -3, -1, 4]]
    M = np.full((26, 26), -1.0)
    for i, r in enumerate(tri):
        for j, v in enumerate(r):
            x, y = ord(order[i]) - 65, ord(order[j]) - 65
            M[x, y] = M[y, x] = v
    return M


BL = blosum()


def align(a, b, go=10.0, ge=0.5):
    """Global affine alignment with free end gaps. Returns for every position of a its position in b (-1 = gap)
    and the identity over the aligned columns."""
    A = np.frombuffer(a.encode(), np.uint8) - 65
    B = np.frombuffer(b.encode(), np.uint8) - 65
    n, m = len(a), len(b)
    S = BL[np.clip(A, 0, 25)][:, np.clip(B, 0, 25)].tolist()
    inf = -1e9
    Mx = [[0.0] * (m + 1)]
    X, Y = [inf] * (m + 1), None
    tb = np.zeros((n + 1, m + 1), np.int8)
    ext = np.zeros((n + 1, m + 1), np.int8)                      # bit 1: gap in b extends, bit 2: gap in a extends
    for i in range(1, n + 1):
        prev, row, y, s = Mx[-1], [0.0] * (m + 1), inf, S[i - 1]
        for j in range(1, m + 1):
            o1, o2 = prev[j] - go, X[j] - ge
            if o2 > o1:
                X[j] = o2
                ext[i, j] |= 1
            else:
                X[j] = o1
            o1, o2 = row[j - 1] - go, y - ge
            if o2 > o1:
                y = o2
                ext[i, j] |= 2
            else:
                y = o1
            d = prev[j - 1] + s[j - 1]
            if d >= X[j] and d >= y:
                row[j], tb[i, j] = d, 0
            elif X[j] >= y:
                row[j], tb[i, j] = X[j], 1
            else:
                row[j], tb[i, j] = y, 2
        Mx.append(row)
    last_row = max(range(m + 1), key=lambda j: Mx[n][j])
    last_col = max(range(n + 1), key=lambda i: Mx[i][m])
    i, j = (n, last_row) if Mx[n][last_row] >= Mx[last_col][m] else (last_col, m)
    out, state = np.full(n, -1), 0
    while i > 0 and j > 0:
        if state == 0:
            state = int(tb[i, j])
            if state == 0:
                out[i - 1] = j - 1
                i, j = i - 1, j - 1
        elif state == 1:
            more = ext[i, j] & 1
            i -= 1
            state = 1 if more else 0
        else:
            more = ext[i, j] & 2
            j -= 1
            state = 2 if more else 0
    ok = out >= 0
    ident = float(np.mean([a[p] == b[out[p]] for p in np.where(ok)[0]])) if ok.any() else 0.0
    return out, ident


def _align_job(p):
    return p[0], p[1], *align(p[2], p[3])


class Seqs:
    """Sequences of the selected surfaces and all pairwise alignments between DISTINCT sequences that share
    enough 3-mers to be related (cheap pre-filter)."""

    def __init__(self, a, sel, workers):
        ent = json.load(open(Path(a.pdb) / "entities.json"))
        self.seq = {}
        for s in sel:
            p, e, *_ = K.parse_name(s["name"])
            v = ent.get(f"{p}_{e}")
            if v and v["seq"]:
                self.seq[s["split"], s["id"]] = v["seq"]
        uniq = sorted(set(self.seq.values()))
        kmers = [{u[i:i + 3] for i in range(len(u) - 2)} for u in uniq]
        jobs = [(i, j, uniq[i], uniq[j]) for i in range(len(uniq)) for j in range(len(uniq))
                if i != j and len(kmers[i] & kmers[j]) >= 0.05 * max(1, min(len(kmers[i]), len(kmers[j])))]
        f = Path(a.out) / "alignments.npz"
        self.uniq, self.ix = uniq, {u: i for i, u in enumerate(uniq)}
        self.al = {}
        if f.exists():
            z = np.load(f, allow_pickle=True)
            if list(z["uniq"]) == uniq:
                self.al = z["al"].item()
        if not self.al and jobs:
            print(f"aligning {len(jobs)} pairs of {len(uniq)} distinct sequences", flush=True)
            with ProcessPoolExecutor(max(1, workers)) as ex:
                for i, j, m, idn in ex.map(_align_job, jobs, chunksize=32):
                    self.al[i, j] = (m, idn)
            np.savez(f, uniq=np.array(uniq), al=np.array(self.al, dtype=object))

    def get(self, sa, sb):
        if sa == sb:
            return np.arange(len(sa)), 1.0
        m, idn = self.al.get((self.ix[sa], self.ix[sb]), (None, 0.0))
        short = m is None or (m >= 0).sum() < 0.5 * min(len(sa), len(sb))      # a short overlap says nothing
        return (None, 0.0) if short else (m, idn)


# ------------------------------------------------------------- statistics
def spins(cen, n=N_SPIN, seed=0):
    """[n, P] patch permutation-like index maps: random rotations of the patch centres, nearest patch."""
    rng = np.random.default_rng(seed)
    u = cen - cen.mean(0)
    u = u / (np.linalg.norm(u, axis=1, keepdims=True) + 1e-9)
    Q = np.linalg.qr(rng.normal(size=(n, 3, 3)))[0]
    Q[np.linalg.det(Q) < 0, :, 0] *= -1
    return np.stack([np.argmax(u @ q @ u.T, 1) for q in Q])


def spin_test(imp, prop, sp):
    """Spearman(importance, property) minus its mean over spins, the raw value, and the one-sided p-value."""
    from scipy.stats import rankdata
    if np.ptp(prop) == 0 or np.ptp(imp) == 0:
        return np.nan, np.nan, np.nan
    r = rankdata(prop)
    r = (r - r.mean()) / r.std()
    X = np.vstack([imp[None], imp[sp]])
    X = np.apply_along_axis(rankdata, 1, X)
    sd = X.std(1)
    X = (X - X.mean(1, keepdims=True)) / np.where(sd > 0, sd, 1)[:, None]
    rho = X @ r / len(r)
    return rho[0] - rho[1:].mean(), rho[0], (1 + (rho[1:] >= rho[0]).sum()) / len(rho)


def patch_mean(v, pid, P):
    n = np.bincount(pid, minlength=P)
    return np.bincount(pid, v, minlength=P) / np.maximum(n, 1)


# ------------------------------------------------------------- tests
def cmd_test(a):
    tags = [Path(r).name for r in a.runs]
    sel = [s for s in S2.selection(a.pdb) if (Path(a.out) / "residues" / f"{s['split']}_{s['id']}.npz").exists()]
    key = lambda s: (s["split"], s["id"])
    R = {key(s): dict(np.load(Path(a.out) / "residues" / f"{s['split']}_{s['id']}.npz")) for s in sel}
    SQ = Seqs(a, sel, a.workers)
    sel = [s for s in sel if key(s) in SQ.seq]
    print(f"test: {len(sel)} surfaces", flush=True)
    occ = {sp: {t: S1.load_maps(a.out, sp, t, ["full", "occ64", "cen"]) for t in tags} for sp in ("train", "test")}
    where = {sp: {str(g): i for i, g in enumerate(occ[sp][tags[0]]["ids"])} for sp in occ}
    sel = [s for s in sel if s["id"] in where[s["split"]]]
    cls = {key(s): int(s["class_id"]) for s in sel}
    zs = lambda d: (d - np.nanmean(d)) / (np.nanstd(d) + 1e-9)

    def maps(s, c, b=None):
        """Seed-mean importance of every patch for class c, or for 'c rather than b'."""
        out = []
        for t in tags:
            m, i = occ[s["split"]][t], where[s["split"]][s["id"]]
            f, o = m["full"][i].astype(np.float64), m["occ64"][i].astype(np.float64)
            if b is None:
                out.append(zs(S1.lp(f[None], np.array([c]))[0] - S1.lp(o[None], np.array([c]))[0]))
            else:
                out.append(zs((f[c] - f[b]) - (o[:, c] - o[:, b])))
        return np.mean(out, 0)
    cen_of = lambda s: occ[s["split"]][tags[0]]["cen"][where[s["split"]][s["id"]]]

    # sequence profiles per class: for every class, distribution over (residue type or 'absent') at the
    # columns of a reference sequence, each distinct protein weighted equally
    by = defaultdict(list)
    for s in sel:
        by[cls[key(s)]].append(s)

    def profile(c, refseq):
        acc = defaultdict(list)
        for s in by[c]:
            q = SQ.seq[key(s)]
            m, idn = SQ.get(refseq, q)
            if m is None or idn < 0.3:
                continue
            obs = np.zeros(len(q) + 1, bool)
            o = R[key(s)]["observed"]
            obs[o[o <= len(q)] - 1] = True
            col = np.zeros((len(refseq), 21))
            for p, j in enumerate(m):
                if j >= 0 and obs[j] and q[j] in AA:
                    col[p, AA.index(q[j])] = 1
                else:
                    col[p, 20] = 1
            acc[s["protein"]].append(col)
        return np.mean([np.mean(v, 0) for v in acc.values()], 0) if acc else None
    refseq = {c: max((SQ.seq[key(s)] for s in v), key=lambda q: sum(SQ.seq[key(x)] == q for x in v)) for c, v in by.items()}
    sib = {}
    for c in by:                                                 # sibling = class the networks confuse it with most, among homologs
        hom = [d for d in by if d != c and SQ.get(refseq[c], refseq[d])[1] >= 0.4 and SQ.get(refseq[c], refseq[d])[0] is not None
               and (SQ.get(refseq[c], refseq[d])[0] >= 0).mean() >= 0.5]
        if not hom:
            continue
        logit = np.mean([occ[s["split"]][t]["full"][where[s["split"]][s["id"]]] for s in by[c] for t in tags], 0)
        sib[c] = max(hom, key=lambda d: logit[d] if d < len(logit) else -1e9)
    diff = {}
    for c, b in sib.items():
        pa, pb = profile(c, refseq[c]), profile(b, refseq[c])
        if pa is not None and pb is not None:
            diff[c] = 0.5 * np.abs(pa - pb).sum(1)
    # conservation among homologous PROTEINS (one sequence per protein, 25-95 % identity)
    one = {}
    for s in sel:
        one.setdefault(s["protein"], SQ.seq[key(s)])

    rows = []
    for n, s in enumerate(sel):
        k, c = key(s), cls[key(s)]
        r, q = R[k], SQ.seq[key(s)]
        I = maps(s, c)
        P = int(r["pid"].max()) + 1
        I, cen = I[:P], cen_of(s)[:P]
        if not np.isfinite(I).all() or P < 10:
            continue
        sp = spins(cen, seed=n)
        row = {"split": s["split"], "id": s["id"], "name": s["name"], "cls": c, "protein": s["protein"]}

        def add(lab, imp, node_value):
            node_value = np.asarray(node_value, float)
            if np.ptp(node_value) > 0:
                row[lab], row[lab + "_rho"], row[lab + "_p"] = spin_test(imp, patch_mean(node_value.astype(float), r["pid"], P), sp)
        for j, nm in enumerate(("nucleic", "protein_contact", "ligand")):
            add(f"T1_{nm}", I, r["contact"][:, j])
        inside = np.clip(r["res"] - 1, 0, len(q) - 1)
        homs = [(m, h) for h in set(one.values()) if h != q for m, idn in [SQ.get(q, h)]
                if m is not None and 0.25 <= idn <= 0.95 and (m >= 0).mean() >= 0.5]
        if len(homs) >= 3:
            cons = np.mean([[j >= 0 and q[p] == h[j] for p, j in enumerate(m)] for m, h in homs], 0)
            add("T2_conservation", I, cons[inside])
        if c in diff:
            m, idn = SQ.get(q, refseq[c])
            if m is not None:
                d = np.array([diff[c][j] if j >= 0 else 0.0 for j in m])
                d = np.maximum(d, np.maximum(np.r_[d[1:], 0], np.r_[0, d[:-1]]))     # neighbours of a missing residue count
                J = maps(s, c, sib[c])[:P]
                add("T3_differences", J, d[inside])
                add("T3_differences_generic_map", I, d[inside])                       # control: the non-contrastive map
        rows.append(row)
        if (n + 1) % 500 == 0:
            print(f"  {n + 1}/{len(sel)}", flush=True)

    # T4: matched patches vs aligned residues
    z = np.load(Path(a.out) / "matches.npz")
    t4 = []
    sets = {}

    def patch_res(k):
        if k not in sets:
            r = R[k]
            sets[k] = [set(r["res"][r["pid"] == p].tolist()) for p in range(int(r["pid"].max()) + 1)]
        return sets[k]
    rng = np.random.default_rng(0)
    for i in np.where(z["kind"] == "same")[0]:
        kx, kr = (str(z["x_split"][i]), str(z["x"][i])), ("train", str(z["ref"][i]))
        if kx not in R or kr not in R or kx not in SQ.seq or kr not in SQ.seq:
            continue
        m, idn = SQ.get(SQ.seq[kr], SQ.seq[kx])
        if m is None:
            continue
        pr, px = patch_res(kr), patch_res(kx)
        to = [{int(m[x - 1]) + 1 for x in S if x <= len(m) and m[x - 1] >= 0} for S in pr]

        def hit(mm):
            v = [bool(to[p] & px[q]) for p, q in enumerate(mm[:len(pr)]) if 0 <= q < len(px) and to[p]]
            return float(np.mean(v)) if v else np.nan
        perm = z["m_fused"][i].copy()
        ok = np.where(perm >= 0)[0]
        perm[ok] = perm[rng.permutation(ok)]
        t4.append({"cls": int(z["cls"][i]), "protein": str(z["protein"][i]), "same_protein": int(z["protein"][i] == z["ref_protein"][i]),
                   "identity": idn, "fused": hit(z["m_fused"][i]), "embeddings": hit(z["m_emb"][i]), "geodesics": hit(z["m_geo"][i]),
                   "chance": hit(perm)})
    od = Path(a.out) / "step3_report"
    od.mkdir(parents=True, exist_ok=True)
    json.dump({"rows": rows, "t4": t4, "sibling": {str(k): int(v) for k, v in sib.items()},
               "n_diff_columns": {str(k): float((v > 0.5).sum()) for k, v in diff.items()}}, open(od / "tests.json", "w"), default=float)
    print(f"test: {len(rows)} surfaces tested, {len(t4)} matched pairs, {len(diff)} classes with a sibling")


def cmd_report(a):
    od = Path(a.out) / "step3_report"
    T = json.load(open(od / "tests.json"))
    names = {r["class_id"]: r["top_names"].split(" (")[0] for r in csv.DictReader(open(Path(a.pdb) / "class_names.csv"))}
    rows, J, L = T["rows"], {"tests": {}}, []
    w = L.append
    w("# Step 3: do the important patches mean something biologically?\n")
    w(f"{len(rows)} surfaces placed on their PDB atoms, {len({r['protein'] for r in rows})} distinct proteins, {len({r['cls'] for r in rows})} classes.\n")
    w("Effect = Spearman correlation between patch importance and the property, minus its mean when the map is randomly rotated on "
      "the surface (spin test). 0 = no relation beyond the map's smoothness. CI over distinct proteins.\n")
    w("| Test | effect [95 % CI] | raw correlation | proteins | surfaces | surfaces with p < 0.05 (chance 5-9 %) |")
    w("|---|---|---|---|---|---|")
    for lab, txt in (("T1_nucleic", "T1 contact with DNA / RNA"), ("T1_protein_contact", "T1 contact with another protein chain"),
                     ("T1_ligand", "T1 contact with a ligand / ion"), ("T2_conservation", "T2 sequence conservation among homologs"),
                     ("T3_differences", "T3 residues that differ from the sibling class (contrastive map)"),
                     ("T3_differences_generic_map", "T3 control: same residues, ordinary map")):
        for sub, ok in (("", lambda r: True), (", test surfaces only", lambda r: r["split"] == "test")):
            x = [r for r in rows if np.isfinite(r.get(lab, np.nan)) and ok(r)]
            if len(x) < 5:
                continue
            st = K.cluster_bootstrap([r[lab] for r in x], [r["protein"] for r in x])
            p5 = np.mean([r[lab + "_p"] < 0.05 for r in x])
            J["tests"][lab + sub] = {"effect": st, "n": len(x), "p05": float(p5)}
            w(f"| {txt}{sub} | {st[0]:+.3f} [{st[1]:+.3f}, {st[2]:+.3f}] | {np.mean([r[lab + '_rho'] for r in x]):+.3f} | {st[3]} | {len(x)} | {100 * p5:.0f} % |")
    w("\n## Sibling classes (T3)\n")
    w("| Class | Sibling | differing residues | effect | surfaces |")
    w("|---|---|---|---|---|")
    g = defaultdict(list)
    for r in rows:
        if np.isfinite(r.get("T3_differences", np.nan)):
            g[r["cls"]].append(r["T3_differences"])
    for c, v in sorted(g.items(), key=lambda t: -len(t[1])):
        b = T["sibling"][str(c)]
        w(f"| {c} {names.get(str(c), '')[:38]} | {b} {names.get(str(b), '')[:38]} | {T['n_diff_columns'][str(c)]:.0f} | {np.mean(v):+.3f} | {len(v)} |")
    w("\n## T4: are the patch matches of step 2 right?\n")
    w("Share of matched patches that carry at least one pair of aligned residues:\n")
    w("| Pairs | fused | embeddings only | geodesics only | random matching | pairs |")
    w("|---|---|---|---|---|---|")
    J["T4"] = {}
    for lab, ok in (("same protein", lambda t: t["same_protein"]), ("different protein, same class", lambda t: not t["same_protein"])):
        x = [t for t in T["t4"] if ok(t) and np.isfinite(t["fused"])]
        if x:
            J["T4"][lab] = {k: float(np.nanmean([t[k] for t in x])) for k in ("fused", "embeddings", "geodesics", "chance")}
            w(f"| {lab} | " + " | ".join(f"{100 * J['T4'][lab][k]:.0f} %" for k in ("fused", "embeddings", "geodesics", "chance")) + f" | {len(x)} |")
    (od / "summary.md").write_text("\n".join(L) + "\n")
    json.dump(J, open(od / "summary.json", "w"), indent=1, default=float)
    examples(a, od)
    print("\n".join(L))


def examples(a, od):
    """ChimeraX attribute files (open the PDB entry, open the .defattr, colour by attribute) for one surface per class."""
    d = od / "chimerax"
    d.mkdir(exist_ok=True)
    seen = set()
    tags = [Path(r).name for r in a.runs]
    M = {sp: S1.load_maps(a.out, sp, tags[0], ["y"]) for sp in ("train", "test")}
    imp = {sp: S2.pct_rank(S2.importance(a, sp, M[sp]["ids"])) for sp in M}
    ix = {sp: {str(g): i for i, g in enumerate(M[sp]["ids"])} for sp in M}
    for s in sorted(S2.selection(a.pdb), key=lambda s: s["split"] != "test"):
        f = Path(a.out) / "residues" / f"{s['split']}_{s['id']}.npz"
        if s["class_id"] in seen or not f.exists() or s["id"] not in ix[s["split"]]:
            continue
        seen.add(s["class_id"])
        r = np.load(f)
        v = imp[s["split"]][ix[s["split"]][s["id"]]][r["pid"]]
        p, _, asym, auth, model = K.parse_name(s["name"])
        out = [f"# class {s['class_id']}, {s['name']}: patch importance (percentile) per residue (author numbering)",
               "attribute: hipatch_importance", "match mode: any", "recipient: residues"]
        num = dict(zip(r["observed"].tolist(), r["auth"].tolist()))
        for q in np.unique(r["res"]):
            out.append(f"\t/{auth}:{num[int(q)]}\t{np.nanmean(v[r['res'] == q]):.3f}")
        (d / f"class{int(s['class_id']):02d}_{p}_{auth}.defattr").write_text("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["map", "test", "report"])
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pdb", required=True)
    ap.add_argument("--data-root")
    ap.add_argument("--unrotated", help="unrotated (paper-release) graphs; omit if the model's graphs are unrotated")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"map": cmd_map, "test": cmd_test, "report": cmd_report}[a.what](a)


if __name__ == "__main__":
    main()
