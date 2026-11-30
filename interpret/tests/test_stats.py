#!/usr/bin/env python3
"""Alignment and spin test behave: known alignments, textbook identity, calibrated p-values, power."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import step3 as S3  # noqa: E402

a = "MSGRGKQGGKTRAKAKTRSSRAGLQFPVGRVHRLLRKGNYAERVGAGAPVYLAAVLEYLTAEILELAGNAARDNKKTRIIPRHLQLAVRNDEELNKLLGRVTIAQGGVLPNIQSVLLPKKTESSKSAKSK"
m, idn = S3.align(a, a)
assert (m == np.arange(len(a))).all() and idn == 1
b = a[:40] + a[50:]                                    # 10-residue deletion
m, idn = S3.align(a, b)
assert idn == 1.0 and (m[40:50] == -1).sum() >= 9 and m[60] == 50 and m[10] == 10, (m[35:55], idn)
m, idn = S3.align(a[14:], "GSHM" + a)                  # extra N-terminal tag
assert idn == 1.0 and m[0] == 18
h2b = "MPEPAKSAPAPKKGSKKAVTKAQKKDGKKRKRSRKESYSIYVYKVLKQVHPDTGISSKAMGIMNSFVNDIFERIAGEASRLAHYNKRSTITSREIQTAVRLLLPGELAKHAVSEGTKAVTKYTSAK"
print(f"H2A vs H2B identity {S3.align(a, h2b)[1]:.2f} (distant homologs: expect about 0.15-0.3)")
rng = np.random.default_rng(0)
x = rng.normal(size=(64, 3))
x /= np.linalg.norm(x, axis=1, keepdims=True)
K = np.exp(-((x[:, None] - x[None]) ** 2).sum(-1) / 0.3)        # smooth random fields on a sphere
Lc = np.linalg.cholesky(K + 1e-6 * np.eye(64))
field = lambda: Lc @ rng.normal(size=64)
p0, p1 = [], []
for i in range(300):
    f, g, sp = field(), field(), S3.spins(x, seed=i)
    p0.append(S3.spin_test(f, (g > 0.5).astype(float) + 1e-3 * g, sp)[2])
    p1.append(S3.spin_test(f + 0.7 * g, (g > 0.5).astype(float) + 1e-3 * g, sp)[2])
fpr, power = np.mean(np.array(p0) < .05), np.mean(np.array(p1) < .05)
naive = np.mean([abs(np.corrcoef(field(), field())[0, 1]) > 0.246 for _ in range(300)])
print(f"spin test: false positives {fpr:.3f} (nominal 0.05; a naive correlation test gives {naive:.2f}), power {power:.2f}")
assert fpr < 0.10 and power > 0.5
print("PASSED")
