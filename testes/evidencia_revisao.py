"""Antes e depois das correções (IA.md, episódios 2 a 4)."""
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [RAIZ, os.path.join(RAIZ, "cenarios")]
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

from cenarios import cenario3 as c3
from cenarios.controle import ControladorRR, executar
from cinematica import panda as pk
from simulacao.sim import PandaSim

print("1. POSE ESPELHADA NA CINEMÁTICA INVERSA")
T = pk.fkine(pk.Q_HOME)
T[:3, :3] = T[:3, :3] @ np.diag([-1.0, 1.0, 1.0])
print(f"   erro angular que a IK enxergava: {np.linalg.norm(pk.erro_pose(T, pk.fkine(pk.Q_HOME))):.3f}"
      "   -> por isso, ANTES, respondia sucesso = True")
r = pk.ikine(T)
print(f"   DEPOIS: sucesso = {r.sucesso}  ({r.motivo})")

print("\n2. GANHO MÁXIMO DA DLS")
s = np.linspace(1e-5, 0.2, 200001)
lam = np.array([pk.lambda_dls(x) for x in s])
g = s / (s ** 2 + lam ** 2)
print(f"   ANTES (conta de λ fixo)  : {(s / (s ** 2 + 0.04 ** 2)).max():.1f}")
print(f"   DEPOIS (λ variável usado): {g.max():.1f}, em σ = {s[g.argmax()]:.3f}")

print("\n3. TERMO DE LIMITES NO CENÁRIO 3")
sim, traj, q0 = PandaSim(), c3.montar(), c3.q_repouso()
for nome, k in (("ANTES  (com o termo)", 0.5), ("DEPOIS (sem o termo)", 0.0)):
    df = executar(sim, traj, ControladorRR("dls", nulo="w", k_nulo=4.0, k_lim=k), q0)
    print(f"   {nome}: erro máximo {df.e_pos.max() * 1e3:.2f} mm, "
          f"freando no limite {df.lim_pos.mean() * 100:.1f} % do tempo")
