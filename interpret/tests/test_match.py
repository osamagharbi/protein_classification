#!/usr/bin/env python3
"""fgw_match recovers a known permutation of a synthetic patch graph, also when the embeddings are noisy."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import step2 as S2  # noqa: E402

rng = np.random.default_rng(0)
x = rng.normal(size=(60, 3))
x /= np.linalg.norm(x, axis=1, keepdims=True)
D = np.arccos(np.clip(x @ x.T, -1, 1))
E = rng.normal(size=(60, 16))
unit = lambda v: v / np.linalg.norm(v, axis=1, keepdims=True)
perm = rng.permutation(60)
for noise, alpha, need in ((0.0, 1.0, 0.99), (0.0, 0.5, 0.99), (1.0, 0.5, 0.9), (1.0, 1.0, 0.0)):
    m, _ = S2.fgw_match(unit(E), unit(E[perm] + noise * rng.normal(size=E.shape)), D, D[np.ix_(perm, perm)], alpha)
    acc = float((perm[m] == np.arange(60)).mean())
    print(f"noise {noise} alpha {alpha}: {100 * acc:.0f} % of patches matched correctly")
    assert acc >= need
print("PASSED")
