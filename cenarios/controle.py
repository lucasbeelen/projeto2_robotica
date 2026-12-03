"""Controle de velocidade em malha fechada (resolved-rate).

    qd = J#(q) (xd_d + K (x_d - x)) + (I - J+ J) qd_0

q e x são medidos no simulador.
Limite de posição: a junta freia ao se aproximar.
Limite de velocidade: o vetor qd inteiro é escalonado.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from cinematica import panda as pk

TAU_LIM = 0.15  # s — constante de frenagem perto do limite de posição


def gradiente_w(q, h=1e-5):
    """Gradiente numérico de w(q)."""
    g = np.zeros(pk.N)
    for i in range(pk.N):
        dq = np.zeros(pk.N)
        dq[i] = h
        g[i] = (pk.manipulabilidade(pk.jacob0(q + dq)).w
                - pk.manipulabilidade(pk.jacob0(q - dq)).w) / (2 * h)
    return g


class ControladorRR:
    def __init__(self, metodo="dls", Kp=8.0, Ko=8.0, eps=0.04, lam_max=0.04,
                 lam_fixo=None, nulo=None, k_nulo=2.0, k_lim=0.0):
        self.metodo = metodo
        self.K = np.diag([Kp] * 3 + [Ko] * 3)
        self.eps, self.lam_max, self.lam_fixo = eps, lam_max, lam_fixo
        self.nulo = nulo          # None | 'w' (maximiza manipulabilidade)
        self.k_nulo = k_nulo
        self.k_lim = k_lim        # afastamento dos limites

    def calcular(self, q, T, p_d, R_d, v_d, w_d):
        J = pk.jacob0(q)
        man = pk.manipulabilidade(J)
        e = pk.erro_pose(pk.montar_T(R_d, p_d), T)
        xd_ref = np.concatenate([v_d, w_d]) + self.K @ e

        if self.metodo == "pinv":
            lam = 0.0
            Jp = pk.pinv(J)
        else:
            lam = self.lam_fixo if self.lam_fixo is not None else \
                pk.lambda_dls(man.sigma_min, self.eps, self.lam_max)
            Jp = pk.dls(J, lam)
        qd = Jp @ xd_ref

        if self.nulo == "w":
            meio = 0.5 * (pk.Q_MIN + pk.Q_MAX)
            faixa = pk.Q_MAX - pk.Q_MIN
            qd0 = self.k_nulo * gradiente_w(q) - self.k_lim * (q - meio) / faixa ** 2
            qd += (np.eye(pk.N) - pk.pinv(J) @ J) @ qd0
        return qd, e, man, lam


def aplicar_limites(q, qd):
    """Devolve (qd limitado, se freou por posição, fator de escala)."""
    qd = qd.copy()
    sup = (pk.Q_MAX - q) / TAU_LIM
    inf = (pk.Q_MIN - q) / TAU_LIM
    flag_pos = bool(np.any(qd > sup) or np.any(qd < inf))
    qd = np.minimum(np.maximum(qd, inf), sup)
    razao = np.max(np.abs(qd) / pk.QD_MAX)
    s = 1.0 / razao if razao > 1.0 else 1.0
    return qd * s, flag_pos, s


def executar(sim, traj, ctrl, q0, t_extra=0.5, decim=5, ao_passo=None, renderizar=None):
    """Roda a trajetória no MuJoCo e devolve um DataFrame com as medidas."""
    sim.reset(q0)
    n_passos = int(np.ceil((traj.T + t_extra) / sim.dt))
    reg = []
    for k in range(n_passos + 1):
        t = k * sim.dt
        q = sim.q()
        T = sim.T_tcp()
        p_d, R_d, v_d, w_d = traj(min(t, traj.T))
        qd_cru, e, man, lam = ctrl.calcular(q, T, p_d, R_d, v_d, w_d)
        qd_cmd, flag_pos, s = aplicar_limites(q, qd_cru)
        sim.comandar_velocidade(qd_cmd)
        sim.mover_alvo(p_d)
        if ao_passo is not None:
            ao_passo(t, sim)

        if k % decim == 0:
            tw = sim.twist_tcp()
            reg.append(np.concatenate([
                [t], q, sim.qd(), qd_cmd, qd_cru, p_d, T[:3, 3], v_d, tw[:3], w_d, tw[3:],
                [np.linalg.norm(e[:3]), np.linalg.norm(e[3:]), man.w, man.sigma_min,
                 man.kappa, lam, s, float(flag_pos)],
            ]))
        sim.passo()

    cols = (["t"] + [f"q{i}" for i in range(1, 8)] + [f"qd{i}" for i in range(1, 8)]
            + [f"qdcmd{i}" for i in range(1, 8)] + [f"qdcru{i}" for i in range(1, 8)]
            + ["xd", "yd", "zd", "x", "y", "z", "vxd", "vyd", "vzd", "vx", "vy", "vz",
               "wxd", "wyd", "wzd", "wx", "wy", "wz",
               "e_pos", "e_ori", "w", "sigma_min", "kappa", "lambda", "escala", "lim_pos"])
    return pd.DataFrame(np.array(reg), columns=cols)
