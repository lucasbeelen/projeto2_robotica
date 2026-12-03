"""Parte A: cinemática direta x MuJoCo em 25 configurações."""
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

from cinematica import panda as pk
from simulacao.sim import PandaSim


def configuracoes(rng):
    cfgs = [("home", pk.Q_HOME.copy())]
    for i in range(pk.N):
        for nome, lim in (("min", pk.Q_MIN[i]), ("max", pk.Q_MAX[i])):
            q = pk.Q_HOME.copy()
            q[i] = lim
            cfgs.append((f"q{i + 1}={nome}", q))
    for k in range(10):
        cfgs.append((f"aleatória {k + 1}", rng.uniform(pk.Q_MIN, pk.Q_MAX)))
    return cfgs


def main():
    sim = PandaSim()
    rng = np.random.default_rng(2026)
    linhas = []
    for nome, q in configuracoes(rng):
        sim.set_q(q)
        T_sim = sim.T_tcp()
        T_calc = pk.fkine(q)
        e_p = np.linalg.norm(T_calc[:3, 3] - T_sim[:3, 3]) * 1e3
        e_o = np.degrees(pk.angulo_entre(T_calc[:3, :3], T_sim[:3, :3]))
        linhas.append(dict(config=nome, **{f"q{i + 1}": q[i] for i in range(7)},
                           x_calc=T_calc[0, 3], y_calc=T_calc[1, 3], z_calc=T_calc[2, 3],
                           x_sim=T_sim[0, 3], y_sim=T_sim[1, 3], z_sim=T_sim[2, 3],
                           erro_pos_mm=e_p, erro_ori_graus=e_o))
    df = pd.DataFrame(linhas)
    os.makedirs(os.path.join(RAIZ, "figuras", "dados"), exist_ok=True)
    df.to_csv(os.path.join(RAIZ, "figuras", "dados", "parte_a_fk.csv"), index=False)

    print("| config | q (rad) | p calc (m) | p sim (m) | erro pos (mm) | erro ori (°) |")
    print("|---|---|---|---|---|---|")
    for _, r in df.iterrows():
        q = ", ".join(f"{r[f'q{i}']:.2f}" for i in range(1, 8))
        print(f"| {r.config} | [{q}] | ({r.x_calc:.4f}, {r.y_calc:.4f}, {r.z_calc:.4f}) | "
              f"({r.x_sim:.4f}, {r.y_sim:.4f}, {r.z_sim:.4f}) | {r.erro_pos_mm:.2e} | "
              f"{r.erro_ori_graus:.2e} |")
    ok = (df.erro_pos_mm < 1).all() and (df.erro_ori_graus < 0.5).all()
    print(f"\nErro máximo: posição {df.erro_pos_mm.max():.3e} mm, "
          f"orientação {df.erro_ori_graus.max():.3e}°  ->  critério "
          f"(<1 mm, <0,5°): {'ATENDIDO' if ok else 'NÃO ATENDIDO'}")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
