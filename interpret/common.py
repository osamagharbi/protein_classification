"""Shared by every step: loading runs / data (read-only) and the occlusion forward pass.

Occlusion = CUTTING a surface region: its nodes, every edge touching them, and every patch left without
nodes disappear from the graph, then the trained network runs on what remains. No artificial "blank" value
is needed. The trained layers are used as they are (model.node_convs, model._scatter, model.patch_convs,
model.head); with nothing removed the output equals the core forward pass (tests/test_occlusion.py).
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import dgl
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import classify_hierarchical_gnn as C  # noqa: E402  (core, imported read-only)

FINAL = REPO / "data_labels" / "shrec25_final"
# columns of node_input() of the invariant model on geom_14d: 8 invariant channels + distance to the centre
FEATURE_GROUPS = {"potential": [0, 1], "position": [2, 3, 4, 5, 6, 8], "curvature": [7]}
PATCH_FEATURE_GROUPS = list(FEATURE_GROUPS)


# ------------------------------------------------------------------ loading (read-only)
def load_run(run_dir, device, random_init=False):
    run_dir = Path(run_dir)
    res = json.load(open(run_dir / "final_results.json"))
    cfg = res["config"]
    ok = (cfg.get("invariant") and cfg.get("node_backbone") == "gvp" and cfg.get("patch_backbone") == "gin"
          and cfg.get("pool") == "attn" and cfg.get("readout") == "max" and not cfg.get("multi_assign_dirs")
          and not cfg.get("flat") and not cfg.get("node_readout") and not cfg.get("assign_dir2")
          and not cfg.get("patch_inject_all") and not cfg.get("patch_scalar_inject") and not cfg.get("scalar_inject"))
    if not ok:
        raise SystemExit(f"!! {run_dir.name}: only the single-scale invariant model (r25_inv_bidir) is supported")
    if random_init:
        torch.manual_seed(12345)
    model = C.build_model(cfg, cfg["in_dim"], cfg["num_classes"])
    if not random_init:
        state = torch.load(run_dir / "best_model.pt", map_location="cpu", weights_only=False)
        missing, unexpected = model.load_state_dict(state, strict=False)
        bad = [k for k in missing if not k.startswith("proj_head.")] + list(unexpected)
        if bad:
            raise SystemExit(f"!! {run_dir.name}: checkpoint / model mismatch {bad[:5]}")
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, cfg, res


def labels_of(split, label_dir=FINAL):
    names = {"test": ["test_labels.csv"], "train": ["train_split.csv", "val_split.csv"]}[split]
    out = {}
    for n in names:
        for r in csv.DictReader(open(Path(label_dir) / n)):
            out[C.canonical_graph_id(str(r["protein_id"]))] = int(r["class_id"])
    return out


def dataset(cfg, split, labels, data_root=None):
    remap = lambda p: str(Path(data_root) / Path(p).name) if data_root else p
    return C.HierPatchDataset(remap(cfg["graph_dir"]), remap(cfg["assign_dir"]), split, labels,
                              feature_mode=cfg["feature_mode"],
                              use_bidirectional_edges=bool(cfg.get("use_bidirectional_edges")))


def parse_name(name):
    """Train id or test pdb_id -> (pdb, entity, label_asym, auth_asym, model)."""
    p = re.split("[_:]", name.replace("_centered", ""))
    if len(p) != 5:
        raise ValueError(f"unexpected surface name {name!r}")
    return p[0].lower(), p[1], p[2], p[3], int(p[4].replace("model", ""))


def test_names(meta_csv):
    """Anonymous test id -> original name (pdb_entity:chain:chain_modelN), from the organisers' ground truth."""
    return {r["protein_id"]: r["pdb_id"] for r in csv.DictReader(open(meta_csv))}


# ------------------------------------------------------------------ occlusion forward
class Surface:
    """One surface as plain tensors on the device (from a core dataset item)."""

    def __init__(self, gn, gp, device):
        u, v = gn.edges()
        self.attr = gn.ndata["attr"].to(device)
        self.pid = gn.ndata["pid"].to(device).long()
        self.src, self.dst = u.to(device).long(), v.to(device).long()
        pu, pv = gp.edges()
        self.psrc, self.pdst = pu.to(device).long(), pv.to(device).long()
        self.N, self.P = gn.num_nodes(), gp.num_nodes()

    def patch_masks(self, groups):
        """[B, N] keep-masks; groups = bool tensor [B, P], True = REMOVE the patch."""
        return ~groups[:, self.pid]


@torch.no_grad()
def forward(model, s, keep=None, feat=None, want=("logits",)):
    """Run the trained model on B cut / edited copies of one surface.

    keep: bool [B, N] (default: everything kept, B = 1); feat: [B, N, d] node-input override.
    want: 'logits' [B, C], 'ph0' / 'ph' [B, P, D] patch embeddings before / after the patch GNN.
    """
    dev = s.attr.device
    if keep is None:
        keep = torch.ones(1 if feat is None else feat.shape[0], s.N, dtype=torch.bool, device=dev)
    B = keep.shape[0]
    flat = keep.reshape(-1)
    new = torch.cumsum(flat.long(), 0) - 1
    off = torch.arange(B, device=dev).unsqueeze(1)
    e_ok = (keep[:, s.src] & keep[:, s.dst]).reshape(-1)
    src = new[(s.src + off * s.N).reshape(-1)[e_ok]]
    dst = new[(s.dst + off * s.N).reshape(-1)[e_ok]]
    n = int(flat.sum())
    bn = dgl.graph((src, dst), num_nodes=n)
    bn.ndata["attr"] = s.attr.repeat(B, 1)[flat]
    h = model.node_input(s.attr).repeat(B, 1)[flat] if feat is None else feat.reshape(B * s.N, -1)[flat]
    last = len(model.node_convs) - 1
    for i, (conv, norm) in enumerate(zip(model.node_convs, model.node_norms)):
        h_in = h
        h = norm(conv(bn, h))
        if h_in.shape[-1] == h.shape[-1]:
            h = h + h_in
        if i < last:
            h = model.dropout(F.elu(h))
    gpid = (s.pid + off * s.P).reshape(-1)[flat]
    ph = model.pool_proj(model._scatter(h, gpid, B * s.P))
    alive = torch.zeros(B * s.P, dtype=torch.bool, device=dev)
    alive[gpid] = True
    ph0 = ph
    psrc, pdst = (s.psrc + off * s.P).reshape(-1), (s.pdst + off * s.P).reshape(-1)
    ok = alive[psrc] & alive[pdst]
    bp = dgl.graph((psrc[ok], pdst[ok]), num_nodes=B * s.P)
    last = len(model.patch_convs) - 1
    for i, (conv, norm) in enumerate(zip(model.patch_convs, model.patch_norms)):
        ph_in = ph
        ph = norm(conv(bp, ph))
        if ph_in.shape[-1] == ph.shape[-1]:
            ph = ph + ph_in
        if i < last:
            ph = model.dropout(F.elu(ph))
    hg = ph.masked_fill(~alive.unsqueeze(1), float("-inf")).reshape(B, s.P, -1).amax(1)
    out = {"logits": model.head(hg), "ph0": ph0.reshape(B, s.P, -1), "ph": ph.reshape(B, s.P, -1)}
    return tuple(out[w] for w in want) if len(want) > 1 else out[want[0]]


def forward_chunks(model, s, keep=None, feat=None, chunk=64):
    B = (keep if keep is not None else feat).shape[0]
    return torch.cat([forward(model, s, None if keep is None else keep[i:i + chunk],
                              None if feat is None else feat[i:i + chunk]) for i in range(0, B, chunk)])


# ------------------------------------------------------------------ small statistics
def logprob(logits, c):
    return torch.log_softmax(logits.double(), -1)[..., c]


def margin(logits, c):
    """Logit of class c minus the best other class."""
    z = logits.double().clone()
    top = z[..., c].clone()
    z[..., c] = float("-inf")
    return top - z.amax(-1)


def cluster_bootstrap(x, clusters, n=2000, seed=0):
    """Mean of per-cluster means (NaN ignored) with a 95 % cluster-bootstrap CI."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    if not ok.any():
        return float("nan"), float("nan"), float("nan"), 0
    _, inv = np.unique(np.asarray(clusters)[ok], return_inverse=True)
    m = np.bincount(inv, x[ok]) / np.bincount(inv)
    rng = np.random.default_rng(seed)
    b = m[rng.integers(0, len(m), (n, len(m)))].mean(1)
    return float(m.mean()), float(np.quantile(b, .025)), float(np.quantile(b, .975)), len(m)


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 5 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return float("nan")
    from scipy.stats import rankdata
    return float(np.corrcoef(rankdata(a[ok]), rankdata(b[ok]))[0, 1])
