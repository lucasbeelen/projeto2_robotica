"""Cenário 1: reta com perfil trapezoidal, longe de singularidades.

Uso:  python cenarios/cenario1.py [--ver] [--video]
"""
from comum import FIG, VisorAoVivo, argumentos, os, resumo, salvar

import numpy as np

from cenarios.controle import ControladorRR, executar
from cenarios.graficos import figura_juntas_rad, figura_tres_paineis
from cenarios.trajetorias import Segmento
from cinematica import panda as pk
from simulacao.sim import PandaSim

P0 = np.array([0.45, -0.25, 0.30])
P1 = np.array([0.45, 0.25, 0.30])
R = pk.fkine(pk.Q_HOME)[:3, :3]           # garra para baixo, como no repouso


def montar():
    traj = Segmento(P0, P1, R, R, v_max=0.10, a_max=0.20)
    q0 = pk.ikine(pk.montar_T(R, P0), q0=pk.Q_HOME, levantar=True).q
    return traj, q0


def main():
    args = argumentos(__doc__)
    traj, q0 = montar()
    sim = PandaSim()
    visor = VisorAoVivo(sim, args.ver)
    df = executar(sim, traj, ControladorRR("dls"), q0, t_extra=1.0, ao_passo=visor)
    visor.fechar()
    salvar(df, "cenario1")
    figura_tres_paineis(df, "Cenário 1 — reta com perfil trapezoidal (v_max = 0,10 m/s), "
                            "garra para baixo — DLS", os.path.join(FIG, "cenario1.png"))
    figura_juntas_rad(df, "Cenário 1 — juntas em rad e rad/s (limites reais tracejados)",
                      os.path.join(FIG, "cenario1_juntas.png"))
    resumo(df, "Cenário 1")
    if args.video:
        from cenarios.video import video_lado_a_lado
        video_lado_a_lado("cenario1")


if __name__ == "__main__":
    main()
