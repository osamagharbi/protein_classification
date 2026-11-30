#!/usr/bin/env python3
"""Occlusion forward == core model, on real checkpoints and surfaces (a few seconds on CPU).

  1. nothing removed      -> same logits / patch embeddings as the core model
  2. patches removed      -> same logits as the CORE model run on a graph from which those nodes were
                             physically deleted (empty patches dropped, ids compacted)
  3. nodes removed        -> same, for a removal that cuts through patches
  4. feature override     -> overriding the node input with itself changes nothing
"""
import argparse
import sys
from pathlib import Path

import dgl
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as K  # noqa: E402


def physically_cut(gn, gp, keep):
    """Delete nodes from the core graphs: node graph, patch ids and patch graph are rebuilt."""
    sub = dgl.node_subgraph(gn, torch.nonzero(keep).squeeze(1))
    pid = gn.ndata["pid"][keep]
    left = torch.unique(pid)
    new = torch.full((gp.num_nodes(),), -1, dtype=torch.long)
    new[left] = torch.arange(len(left))
    sub.ndata["pid"] = new[pid]
    return sub, dgl.node_subgraph(gp, left)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--labels", default=str(K.FINAL))
    ap.add_argument("--data-root")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--tol", type=float, default=2e-3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    model, cfg, _ = K.load_run(a.run, a.device)
    ds = K.dataset(cfg, "test", K.labels_of("test", a.labels), a.data_root)
    rng = np.random.default_rng(0)
    worst = {"full": 0.0, "patches": 0.0, "nodes": 0.0, "feat": 0.0, "effect": 0.0}
    for i in range(min(a.n, len(ds))):
        gn, gp, _ = ds[i]
        s = K.Surface(gn, gp, a.device)
        core = lambda g, p: model(g.to(a.device), p.to(a.device), g.ndata["pid"].to(a.device), return_patch=True)
        with torch.no_grad():
            z0, ph0 = core(gn, gp)
            z, ph = K.forward(model, s, want=("logits", "ph"))
            worst["full"] = max(worst["full"], float((z - z0).abs().max()), float((ph[0] - ph0).abs().max()))
            groups = torch.zeros(4, s.P, dtype=torch.bool, device=a.device)
            for b, frac in enumerate((1, 3, s.P // 2, s.P - 1)):
                groups[b, torch.as_tensor(rng.permutation(s.P)[:frac], device=a.device)] = True
            masks = torch.cat([s.patch_masks(groups), torch.rand(2, s.N, device=a.device) > 0.3])
            zb = K.forward(model, s, masks)
            for b in range(len(masks)):
                g2, p2 = physically_cut(gn, gp, masks[b].cpu())
                z2, _ = core(g2, p2)
                worst["patches" if b < 4 else "nodes"] = max(worst["patches" if b < 4 else "nodes"],
                                                             float((z2[0] - zb[b]).abs().max()))
            worst["effect"] = max(worst["effect"], float((zb - z0).abs().max()))
            zf = K.forward(model, s, feat=model.node_input(s.attr).repeat(3, 1).reshape(3, s.N, -1))
            worst["feat"] = max(worst["feat"], float((zf - z0).abs().max()))
    print("max |difference| to the core model:", {k: f"{v:.1e}" for k, v in worst.items() if k != "effect"},
          "| largest occlusion effect:", f"{worst['effect']:.2f}")
    bad = [k for k in ("full", "patches", "nodes", "feat") if worst[k] > a.tol]
    if bad or worst["effect"] < 10 * a.tol:
        sys.exit(f"!! FAILED {bad or 'occlusion has no effect'}")
    print("PASSED")


if __name__ == "__main__":
    main()
