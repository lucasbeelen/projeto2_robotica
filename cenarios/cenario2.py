"""Cenário 2: passagem pela singularidade A (braço esticado), pseudo-inversa x DLS.

O TCP vai em linha reta até 1 cm além do alcance máximo, espera e volta.
DLS: λ² = λmax² (1 - (σmin/ε)²) se σmin < ε, senão 0, com ε = λmax = 0,04.
Esse ε fica abaixo do σmin normal de trabalho (0,1 a 0,2). Ganho máximo: 1/ε = 25.

Uso:  python cenarios/cenario2.py [--ver] [--video]
"""
from comum import DAD, FIG, VisorAoVivo, argumentos, os, resumo, salvar

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cenarios.controle import ControladorRR, executar
from cenarios.graficos import figura_juntas_rad, figura_tres_paineis
from cenarios.trajetorias import Pausa, Segmento, Sequencia
from cinematica import panda as pk
from simulacao.sim import PandaSim

Q4_ESTICADO = -(np.arctan(0.0825 / 0.316) + np.arctan(0.0825 / 0.384))
Q_SING = np.array([-1.2, 1.0, 0.0, Q4_ESTICADO, 0.0, 2.9571, 0.0])


def montar():
    T_s = pk.fkine(Q_SING)
    p_s, R = T_s[:3, 3], T_s[:3, :3]
    r = (p_s - pk.P_OMBRO) / np.linalg.norm(p_s - pk.P_OMBRO)
    p0, p1, p2 = p_s - 0.25 * r, p_s + 0.01 * r, p_s - 0.20 * r
    traj = Sequencia([Segmento(p0, p1, R, R, 0.08, 0.15), Pausa(p1, R, 0.6),
                      Segmento(p1, p2, R, R, 0.08, 0.15)], ["ida", "pausa", "volta"])
    semente = Q_SING.copy()
    semente[3], semente[5] = Q4_ESTICADO - 0.8, 2.5
    q0 = pk.ikine(pk.montar_T(R, p0), q0=semente, levantar=True).q
    return traj, q0, p_s, r


def comparacao(dfs, caminho, t_fronteira):
    fig, ax = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    cores = {"pinv": "tab:red", "dls": "tab:blue"}
    rot = {"pinv": "pseudo-inversa pura", "dls": "DLS (λ variável)"}
    for k, df in dfs.items():
        cru = np.abs(df[[f"qdcru{i}" for i in range(1, 8)]].values).max(axis=1)
        med = np.abs(df[[f"qd{i}" for i in range(1, 8)]].values / pk.QD_MAX).max(axis=1)
        ax[0].semilogy(df.t, np.maximum(cru, 1e-3), color=cores[k], label=rot[k])
        ax[1].plot(df.t, med, color=cores[k], label=rot[k])
        ax[2].semilogy(df.t, np.maximum(df.e_pos * 1e3, 1e-3), color=cores[k], label=rot[k])
        ax[3].semilogy(df.t, np.maximum(df.w, 1e-7), color=cores[k], label=f"w — {rot[k]}")
        ax[3].semilogy(df.t, np.maximum(df.sigma_min, 1e-7), color=cores[k], ls="--",
                       label=f"σmin — {rot[k]}")
    ax[0].axhline(pk.QD_MAX.max(), color="k", ls="--", lw=1, label="q̇_max")
    ax[0].set_ylabel("max_i |q̇_i| PEDIDO\npela lei [rad/s] (log)")
    ax[1].axhline(1, color="k", ls="--", lw=1)
    ax[1].set_ylabel("max_i |q̇_i|/q̇max\nmedido no MuJoCo [–]")
    ax[2].set_ylabel("‖e_pos‖ [mm] (log)")
    ax[3].set_ylabel("w e σmin [–] (log)")
    ax[3].set_xlabel("tempo [s]")
    for a in ax:
        a.axvline(t_fronteira, color="crimson", ls=":", lw=1.2)
        a.grid(alpha=0.3, which="both")
        a.legend(fontsize=8, loc="best")
    ax[0].annotate("referência cruza o alcance máximo", (t_fronteira, 1), xycoords=("data", "axes fraction"),
                   xytext=(4, -12), textcoords="offset points", color="crimson", fontsize=8)
    fig.suptitle("Cenário 2 — pseudo-inversa pura × DLS na mesma trajetória (mesmas escalas)",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(caminho, dpi=130)
    plt.close(fig)


def trajetoria_no_mapa(dfs, caminho):
    """Trajetória das juntas sobre o mapa de w(q4, q6)."""
    from matplotlib.colors import LogNorm
    i = int(np.argmin(dfs["dls"].sigma_min.values))
    q2 = dfs["dls"].q2.values[i]
    a = np.linspace(pk.Q_MIN[3], pk.Q_MAX[3], 150)
    b = np.linspace(pk.Q_MIN[5], pk.Q_MAX[5], 150)
    W = np.zeros((b.size, a.size))
    for c, q4 in enumerate(a):
        for r, q6 in enumerate(b):
            W[r, c] = pk.manipulabilidade(pk.jacob0(np.array([-1.2, q2, 0, q4, 0, q6, 0]))).w
    fig, ax = plt.subplots(figsize=(9, 6.5))
    im = ax.pcolormesh(a, b, np.maximum(W, 1e-6), norm=LogNorm(vmin=1e-5, vmax=W.max()),
                       cmap="viridis", shading="auto")
    fig.colorbar(im, ax=ax, label="w = √det(JJᵀ)  (escala log)")
    ax.axvline(Q4_ESTICADO, color="red", lw=2, ls="--", label="singularidade A (q4 = q4*, q5 = 0)")
    for k, cor, rot in (("pinv", "white", "pseudo-inversa pura"), ("dls", "orange", "DLS")):
        df = dfs[k]
        ax.plot(df.q4, df.q6, color=cor, lw=2 if k == "dls" else 1.2, label=f"trajetória — {rot}")
        ax.plot(df.q4.iloc[0], df.q6.iloc[0], "o", color=cor, ms=8)
    ax.set_xlabel("q4 [rad]")
    ax.set_ylabel("q6 [rad]")
    ax.set_title(f"Cenário 2 — trajetória sobre o mapa de w(q4, q6)  (q1 = −1,2, q2 = {q2:.2f}, "
                 "q3 = q5 = q7 = 0)\n● = início", fontsize=10)
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(caminho, dpi=130)
    plt.close(fig)


def main():
    args = argumentos(__doc__)
    traj, q0, p_s, r = montar()
    p0 = traj(0)[0]
    # instante em que a referência atinge o alcance máximo (distância radial = |p_s - ombro|)
    ts = np.linspace(0, traj.T, 4000)
    d = np.array([(traj(t)[0] - p0) @ r for t in ts])
    t_front = float(ts[np.argmax(d >= 0.25)])
    dfs = {}
    for metodo in ("pinv", "dls"):
        sim = PandaSim()
        visor = VisorAoVivo(sim, args.ver)
        dfs[metodo] = executar(sim, traj, ControladorRR(metodo), q0, t_extra=1.0, ao_passo=visor)
        visor.fechar()
        salvar(dfs[metodo], f"cenario2_{metodo}")
        nome = "pseudo-inversa pura" if metodo == "pinv" else "DLS (λ variável, ε = λmax = 0,04)"
        figura_tres_paineis(dfs[metodo], f"Cenário 2 — passagem pela singularidade A — {nome}",
                            os.path.join(FIG, f"cenario2_{metodo}.png"),
                            extra_eventos=[(t_front, "alcance máx.")])
        figura_juntas_rad(dfs[metodo], f"Cenário 2 ({metodo}) — juntas em rad e rad/s",
                          os.path.join(FIG, f"cenario2_{metodo}_juntas.png"))
        resumo(dfs[metodo], f"Cenário 2 — {nome}")
    comparacao(dfs, os.path.join(FIG, "cenario2_comparacao.png"), t_front)
    trajetoria_no_mapa(dfs, os.path.join(FIG, "cenario2_mapa_w.png"))
    np.save(os.path.join(DAD, "cenario2_q_singular.npy"), Q_SING)
    if args.video:
        from cenarios.video import video_lado_a_lado
        for m in ("pinv", "dls"):
            video_lado_a_lado(f"cenario2_{m}")


if __name__ == "__main__":
    main()
