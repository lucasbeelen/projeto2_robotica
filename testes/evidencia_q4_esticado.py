"""Mostra que o braço esticado do Panda fica em q4 = -0,467, e não em q4 = 0."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cinematica import panda as pk

Q4S = -(np.arctan(0.0825 / 0.316) + np.arctan(0.0825 / 0.384))
rng = np.random.default_rng(0)


def sigma_min_max(q4):
    s = []
    for _ in range(2000):
        q = rng.uniform(pk.Q_MIN, pk.Q_MAX)
        q[3], q[4] = q4, 0.0
        s.append(np.linalg.svd(pk.jacob0(q), compute_uv=False)[-1])
    return np.min(s), np.max(s)


for nome, q4 in (("q4 = 0 (intuição)", 0.0), (f"q4 = q4* = {Q4S:.4f}", Q4S)):
    lo, hi = sigma_min_max(q4)
    print(f"{nome:22s} q5 = 0 : σmin entre {lo:.1e} e {hi:.1e}")

print("\nDistância ombro–punho (m) em função de q4:")
for q4 in (0.0, -0.2, -0.4, Q4S, -0.55, -0.8):
    Ts = pk.fkine_all(np.array([0, 0.3, 0, q4, 0, 1.5, 0]))
    print(f"  q4 = {q4:+.3f}  ->  {np.linalg.norm(Ts[6][:3, 3] - Ts[1][:3, 3]):.4f}")
