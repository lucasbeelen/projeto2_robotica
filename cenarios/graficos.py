"""Figuras dos cenários: juntas, efetuador e manipulabilidade no mesmo eixo de tempo."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cinematica import panda as pk

CORES = plt.cm.tab10(np.arange(7))
QN = [f"q{i}" for i in range(1, 8)]


def _cols(df, pref):
    return df[[f"{pref}{i}" for i in range(1, 8)]].values


def _marcar(axs, instantes):
    for k, (t, rot) in enumerate(sorted(instantes)):
        for ax in axs:
            ax.axvline(t, color="crimson", lw=1.0, ls=":", alpha=0.9)
        axs[0].annotate(rot, (t, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(3, -12 - 11 * k), textcoords="offset points", fontsize=8,
                        color="crimson", bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.5))


def instantes_criticos(df, n_max=3):
    """Instantes de menor σmin, maior |qd| e maior erro."""
    out = []
    i = int(np.argmin(df.sigma_min.values))
    out.append((df.t.values[i], f"σmin mín = {df.sigma_min.values[i]:.3g}"))
    qd = np.abs(_cols(df, "qdcmd")) / pk.QD_MAX
    j = int(np.argmax(qd.max(axis=1)))
    if abs(df.t.values[j] - out[0][0]) > 0.15:
        out.append((df.t.values[j], f"pico |q̇|/q̇max = {qd.max():.2f}"))
    k = int(np.argmax(df.e_pos.values))
    if all(abs(df.t.values[k] - t) > 0.15 for t, _ in out) and df.e_pos.values[k] > 2e-3:
        out.append((df.t.values[k], f"erro máx = {df.e_pos.values[k] * 1e3:.1f} mm"))
    return out[:n_max]


def figura_tres_paineis(df, titulo, caminho, instantes=None, extra_eventos=()):
    instantes = instantes_criticos(df) if instantes is None else instantes
    instantes = list(instantes) + list(extra_eventos)
    t = df.t.values
    q, qd = _cols(df, "q"), _cols(df, "qd")
    qn = 2 * (q - pk.Q_MIN) / (pk.Q_MAX - pk.Q_MIN) - 1      # -1 = limite inf, +1 = sup
    qdn = qd / pk.QD_MAX                                     # ±1 = limite de velocidade

    fig, ax = plt.subplots(6, 1, figsize=(11, 15), sharex=True,
                           gridspec_kw=dict(height_ratios=[1.1, 1.1, 1.1, 0.8, 0.8, 1.0]))
    fig.suptitle(titulo, fontsize=13, fontweight="bold")

    # juntas
    for i in range(7):
        ax[0].plot(t, qn[:, i], color=CORES[i], lw=1.4, label=QN[i])
        ax[1].plot(t, qdn[:, i], color=CORES[i], lw=1.4)
    for a in ax[:2]:
        a.axhline(1, color="k", ls="--", lw=1)
        a.axhline(-1, color="k", ls="--", lw=1)
        a.set_ylim(-1.15, 1.15)
    ax[0].set_ylabel("q normalizado\n(-1 = lim. inf, +1 = sup)")
    ax[1].set_ylabel("q̇ / q̇max  [–]\n(medido no MuJoCo)")
    ax[0].legend(ncol=7, fontsize=8, loc="lower center")
    ax[0].set_title("1 · Juntas (tracejado = limites da folha de dados)", loc="left", fontsize=10)

    # efetuador
    for c, nome, cor in [("x", "x", "tab:red"), ("y", "y", "tab:green"), ("z", "z", "tab:blue")]:
        ax[2].plot(t, df[c + "d"], color=cor, ls="--", lw=1.4, label=f"{nome} desejado")
        ax[2].plot(t, df[c], color=cor, lw=1.0, alpha=0.8, label=f"{nome} medido")
    ax[2].set_ylabel("posição TCP [m]")
    ax[2].legend(ncol=6, fontsize=8, loc="best")
    ax[2].set_title("2 · Efetuador (medido no simulador × desejado)", loc="left", fontsize=10)
    vd = np.linalg.norm(df[["vxd", "vyd", "vzd"]].values, axis=1)
    v = np.linalg.norm(df[["vx", "vy", "vz"]].values, axis=1)
    ax[3].plot(t, vd, "k--", lw=1.4, label="‖v‖ desejada")
    ax[3].plot(t, v, color="tab:orange", lw=1.2, label="‖v‖ medida")
    ax[3].set_ylabel("‖v‖ [m/s]")
    ax[3].legend(fontsize=8, loc="best")
    ax[4].plot(t, df.e_pos * 1e3, color="tab:purple", lw=1.3, label="‖e_pos‖")
    ax[4].set_ylabel("‖e_pos‖ [mm]")
    a4 = ax[4].twinx()
    a4.plot(t, np.degrees(df.e_ori), color="tab:gray", lw=1.0, ls="-.", label="‖e_ori‖")
    a4.set_ylabel("‖e_ori‖ [°]", color="tab:gray")
    h1, l1 = ax[4].get_legend_handles_labels()
    h2, l2 = a4.get_legend_handles_labels()
    ax[4].legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")

    # manipulabilidade
    ax[5].plot(t, df.w, color="tab:blue", lw=1.5, label="w = √det(JJᵀ)")
    ax[5].set_ylabel("w [–]", color="tab:blue")
    a5 = ax[5].twinx()
    a5.plot(t, df.sigma_min, color="tab:red", lw=1.3, label="σmin")
    a5.set_ylabel("σmin [–]", color="tab:red")
    ax[5].set_ylim(bottom=0)
    a5.set_ylim(bottom=0)
    h1, l1 = ax[5].get_legend_handles_labels()
    h2, l2 = a5.get_legend_handles_labels()
    ax[5].legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right")
    ax[5].set_title("3 · Manipulabilidade (calculada com o q medido)", loc="left", fontsize=10)
    ax[5].set_xlabel("tempo [s]")

    _marcar(list(ax), instantes)
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(caminho, dpi=130)
    plt.close(fig)


def figura_juntas_rad(df, titulo, caminho):
    t = df.t.values
    q, qd = _cols(df, "q"), _cols(df, "qd")
    fig, ax = plt.subplots(7, 2, figsize=(12, 13), sharex=True)
    fig.suptitle(titulo, fontsize=12, fontweight="bold")
    for i in range(7):
        ax[i, 0].plot(t, q[:, i], color=CORES[i])
        ax[i, 0].axhline(pk.Q_MIN[i], color="k", ls="--", lw=1)
        ax[i, 0].axhline(pk.Q_MAX[i], color="k", ls="--", lw=1)
        ax[i, 0].set_ylabel(f"q{i + 1} [rad]")
        ax[i, 1].plot(t, qd[:, i], color=CORES[i], label="medido")
        ax[i, 1].plot(t, df[f"qdcru{i + 1}"], color="gray", lw=0.8, alpha=0.6, label="comando cru")
        ax[i, 1].axhline(pk.QD_MAX[i], color="k", ls="--", lw=1)
        ax[i, 1].axhline(-pk.QD_MAX[i], color="k", ls="--", lw=1)
        lim = 1.3 * pk.QD_MAX[i]
        ax[i, 1].set_ylim(-lim, lim)
        ax[i, 1].set_ylabel(f"q̇{i + 1} [rad/s]")
        for a in ax[i]:
            a.grid(alpha=0.3)
    ax[0, 1].legend(fontsize=8)
    ax[-1, 0].set_xlabel("tempo [s]")
    ax[-1, 1].set_xlabel("tempo [s]")
    fig.tight_layout()
    fig.savefig(caminho, dpi=110)
    plt.close(fig)
