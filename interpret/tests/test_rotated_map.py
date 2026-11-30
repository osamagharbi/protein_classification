#!/usr/bin/env python3
"""Residues found from a ROTATED copy of a graph (random rotation, 10 % of the vertices replaced) equal the ones
found from the unrotated graph. Needs a few graphs with structures (fetch_pdb.py structures)."""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import step3 as S3  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--graphs", required=True)
ap.add_argument("--patches", required=True)
ap.add_argument("--structures", required=True)
ap.add_argument("--n", type=int, default=12)
a = ap.parse_args()
torch.set_num_threads(2)
tmp, n, bad = Path(tempfile.mkdtemp()), 0, []
rng = np.random.default_rng(0)
for f in sorted(Path(a.structures).glob("*.npz"))[:a.n]:
    split, gid = f.stem.split("_", 1)
    g, p = Path(a.graphs) / f"{split}_set" / f"{gid}.pt", Path(a.patches) / f"{split}_set" / f"{gid}.pt"
    d = torch.load(g, map_location="cpu", weights_only=False)
    Q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    Q[:, 0] *= np.sign(np.linalg.det(Q))
    Q = torch.from_numpy(Q)
    keep = torch.rand(len(d["pos"])) > 0.1                       # the dropped vertices play the 'other FPS path'
    r = {**d, "xyz_raw": (d["xyz_raw"].double() @ Q.T).float(), "pos": (d["pos"].double() @ Q.T).float(),
         "scalars_raw": torch.where(keep[:, None], d["scalars_raw"], d["scalars_raw"] + 7.0)}
    torch.save(r, tmp / "rot.pt")
    s = {"name": gid}
    _, e0, m0 = S3.map_one((s, g, p, f, None))
    _, e1, m1 = S3.map_one((s, tmp / "rot.pt", p, f, g))
    if e0 or e1:
        bad.append((gid, e0, e1))
        continue
    same = float((m0["res"] == m1["res"]).mean())
    err = float(np.abs(m0["xyz"] - m1["xyz"]).max())
    n += 1
    if same < 0.99 or err > 0.02:
        bad.append((gid, same, err))
print(f"{n} surfaces: residues identical after the rotation was undone; problems: {bad}")
sys.exit(bool(bad) or n == 0)
