"""Cenário 3: retirar a peça da impressora 3D e guardar no recipiente.

Roda com e sem o termo de espaço nulo que aumenta a manipulabilidade w.

Uso:  python cenarios/cenario3.py [--ver] [--video]
"""
from comum import FIG, VisorAoVivo, argumentos, os, resumo, salvar

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

from cenarios.controle import ControladorRR, executar
from cenarios.graficos import figura_juntas_rad, figura_tres_paineis
from cenarios.trajetorias import Pausa, Segmento, Sequencia
from cinematica import panda as pk
from simulacao.sim import PandaSim

def _ry(a):
    return np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])


def _rz(a):
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


R_BAIXO = pk.fkine(pk.Q_HOME)[:3, :3]
# garra inclinada 45° para a frente
R_PEGA = _ry(-np.pi / 4) @ R_BAIXO @ _rz(np.pi / 2)
# postura de referência para a pega, com folga até os limites
Q_PEGA_REF = np.array([0.971, 0.798, -0.988, -1.906, 1.879, 2.784, -0.539])
P_REPOUSO = np.array([0.40, 0.0, 0.50])
P_FRENTE = np.array([0.48, 0.0, 0.20])
P_PEGA = np.array([0.70, 0.0, 0.20])
P_ACIMA_CAIXA = np.array([0.05, 0.55, 0.34])
P_SOLTA = np.array([0.05, 0.55, 0.24])
PECA_INICIAL = np.array([0.70, 0.0, 0.195])


def q_repouso():
    """Postura inicial, com a garra para baixo."""
    return pk.ikine(pk.montar_T(R_BAIXO, P_REPOUSO), q0=Q_PEGA_REF, levantar=True).q


def montar():
    segs = [
        Segmento(P_REPOUSO, P_FRENTE, R_BAIXO, R_PEGA, 0.15, 0.3, w_max=0.8),
        Segmento(P_FRENTE, P_PEGA, R_PEGA, R_PEGA, 0.05, 0.1),
        Pausa(P_PEGA, R_PEGA, 0.8),
        Segmento(P_PEGA, P_FRENTE, R_PEGA, R_PEGA, 0.05, 0.1),
        Segmento(P_FRENTE, P_ACIMA_CAIXA, R_PEGA, R_BAIXO, 0.15, 0.3, w_max=0.8),
        Segmento(P_ACIMA_CAIXA, P_SOLTA, R_BAIXO, R_BAIXO, 0.08, 0.2),
        Pausa(P_SOLTA, R_BAIXO, 0.6),
        Segmento(P_SOLTA, P_ACIMA_CAIXA, R_BAIXO, R_BAIXO, 0.08, 0.2),
    ]
    nomes = ["aproximação", "inserção", "pega", "retirada", "transporte", "descida",
             "solta", "subida"]
    return Sequencia(segs, nomes)


class Garra:
    """Abre e fecha a garra; a peça (mocap) acompanha o TCP."""

    def __init__(self, traj, visor):
        self.traj, self.visor = traj, visor
        i = traj.nomes.index("pega")
        j = traj.nomes.index("solta")
        self.t_fecha = traj.inicios[i] + 0.2
        self.t_abre = traj.inicios[j] + 0.2
        self.offset = None

    def __call__(self, t, sim):
        presa = self.t_fecha <= t < self.t_abre
        sim.garra_abrir(not presa)
        T = sim.T_tcp()
        if presa:
            if self.offset is None:  # registra a pose da peça no frame do TCP
                self.offset = T[:3, :3].T @ (PECA_INICIAL - T[:3, 3])
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, T[:3, :3].ravel())
            sim.mover_peca(T[:3, 3] + T[:3, :3] @ self.offset, q)
        elif t >= self.t_abre:
            sim.mover_peca(np.array([P_SOLTA[0], P_SOLTA[1], 0.035]))
        else:
            sim.mover_peca(PECA_INICIAL, np.array([1.0, 0, 0, 0]))
        self.visor(t, sim)


def instantaneos(df, traj, caminho):
    """Quatro quadros da tarefa, com o q medido."""
    from simulacao.sim import Renderizador

    sim = PandaSim()
    ren = Renderizador(sim, 800, 600)
    ren.camera(azim=60, elev=-18, dist=1.8, alvo=(0.4, 0.15, 0.25))
    garra = Garra(traj, lambda *a: None)
    momentos = [(0.0, "repouso da célula"),
                (traj.inicios[traj.nomes.index("pega")] + 0.5, "pega (dentro da impressora)"),
                (traj.inicios[traj.nomes.index("transporte")] + 2.0, "transporte"),
                (traj.inicios[traj.nomes.index("solta")] + 0.1, "solta no recipiente")]
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.4))
    for a, (t, nome) in zip(ax, momentos):
        k = min(int(np.searchsorted(df.t.values, t)), len(df) - 1)
        sim.set_q(np.array([df[f"q{i}"].values[k] for i in range(1, 8)]))
        garra(t, sim)
        mujoco.mj_forward(sim.m, sim.d)
        a.imshow(ren.imagem())
        a.set_title(f"{nome} (t = {t:.1f} s)")
        a.axis("off")
    fig.suptitle("Cenário 3 — instantâneos do MuJoCo (com espaço nulo)")
    fig.tight_layout()
    fig.savefig(caminho, dpi=100)
    plt.close(fig)


def comparar_w(dfs, traj, caminho):
    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for k, cor in (("sem_nulo", "tab:red"), ("com_nulo", "tab:blue")):
        df = dfs[k]
        ax[0].plot(df.t, df.w, color=cor, label=f"w — {k.replace('_', ' ')}")
        ax[1].plot(df.t, df.e_pos * 1e3, color=cor, label=f"‖e_pos‖ — {k.replace('_', ' ')}")
    for t0, nome in zip(traj.inicios, traj.nomes):
        for a in ax:
            a.axvline(t0, color="gray", lw=0.8, ls=":")
        ax[0].annotate(nome, (t0, 1), xycoords=("data", "axes fraction"), xytext=(2, -10),
                       textcoords="offset points", fontsize=7, color="gray")
    ax[0].set_ylabel("w = √det(JJᵀ) [–]")
    ax[1].set_ylabel("‖e_pos‖ [mm]")
    ax[1].set_xlabel("tempo [s]")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle("Cenário 3 — efeito do espaço nulo: mesma trajetória da ferramenta, "
                 "manipulabilidade diferente", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(caminho, dpi=130)
    plt.close(fig)


def contatos_indevidos(sim):
    """Conta contatos do braço com a cena."""
    n = 0
    for c in sim.d.contact[: sim.d.ncon]:
        b1 = sim.m.body(sim.m.geom_bodyid[c.geom1]).name
        b2 = sim.m.body(sim.m.geom_bodyid[c.geom2]).name
        corpos_robo = ("link", "hand", "finger")
        r1, r2 = b1.startswith(corpos_robo), b2.startswith(corpos_robo)
        if r1 != r2:
            n += 1
    return n


def main():
    args = argumentos(__doc__)
    traj = montar()
    dfs = {}
    for modo in ("sem_nulo", "com_nulo"):
        sim = PandaSim()
        visor = VisorAoVivo(sim, args.ver)
        garra = Garra(traj, visor)
        ctrl = ControladorRR("dls", nulo="w" if modo == "com_nulo" else None,
                             k_nulo=4.0, k_lim=0.0)
        contatos = []

        def passo(t, s, g=garra, c=contatos):
            g(t, s)
            if int(round(t / s.dt)) % 25 == 0:
                c.append(contatos_indevidos(s))

        dfs[modo] = executar(sim, traj, ctrl, q_repouso(), t_extra=1.0, ao_passo=passo)
        visor.fechar()
        salvar(dfs[modo], f"cenario3_{modo}")
        rot = "sem espaço nulo" if modo == "sem_nulo" else "com espaço nulo maximizando w"
        eventos = [(traj.inicios[traj.nomes.index("inserção")], "inserção"),
                   (traj.inicios[traj.nomes.index("transporte")], "transporte")]
        figura_tres_paineis(dfs[modo], f"Cenário 3 — retirar peça da impressora e guardar — {rot}",
                            os.path.join(FIG, f"cenario3_{modo}.png"), extra_eventos=eventos)
        figura_juntas_rad(dfs[modo], f"Cenário 3 ({rot}) — juntas em rad e rad/s",
                          os.path.join(FIG, f"cenario3_{modo}_juntas.png"))
        resumo(dfs[modo], f"Cenário 3 — {rot}")
        print(f"  amostras com contato braço×cena: {sum(x > 0 for x in contatos)} de {len(contatos)}")
    comparar_w(dfs, traj, os.path.join(FIG, "cenario3_comparacao_w.png"))
    instantaneos(dfs["com_nulo"], traj, os.path.join(FIG, "cenario3_instantaneos.png"))
    for modo in dfs:
        print(f"  w médio {modo}: {dfs[modo].w.mean():.4f}   w mínimo: {dfs[modo].w.min():.4f}")
    if args.video:
        from cenarios.video import video_lado_a_lado
        for m in ("sem_nulo", "com_nulo"):
            video_lado_a_lado(f"cenario3_{m}")


if __name__ == "__main__":
    main()
