"""Vídeo da simulação ao lado dos gráficos, a partir do CSV medido.

Uso:  python cenarios/video.py cenario1
"""
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
import pandas as pd

from cinematica import panda as pk
from simulacao.sim import PandaSim, Renderizador

FPS = 25
ALT = 720
TITULOS = {
    "cenario1": "Cenário 1 — reta com perfil trapezoidal (DLS)",
    "cenario2_pinv": "Cenário 2 — singularidade A — pseudo-inversa pura",
    "cenario2_dls": "Cenário 2 — singularidade A — DLS",
    "cenario3_sem_nulo": "Cenário 3 — pega e guarda — sem espaço nulo",
    "cenario3_com_nulo": "Cenário 3 — pega e guarda — com espaço nulo (máx. w)",
}
# câmera (azimute, elevação, distância, ponto olhado) por cenário
CAMERAS = {
    "cenario2": (-30, -15, 2.2, (0.15, -0.45, 0.45)),
    "cenario3": (60, -18, 1.8, (0.4, 0.15, 0.25)),
}


def _painel(df, titulo, largura_px):
    t = df.t.values
    dpi = 100
    fig, ax = plt.subplots(4, 1, figsize=(largura_px / dpi, ALT / dpi), dpi=dpi, sharex=True)
    q = df[[f"q{i}" for i in range(1, 8)]].values
    qd = df[[f"qd{i}" for i in range(1, 8)]].values
    for i in range(7):
        ax[0].plot(t, 2 * (q[:, i] - pk.Q_MIN[i]) / (pk.Q_MAX[i] - pk.Q_MIN[i]) - 1, lw=1)
        ax[1].plot(t, qd[:, i] / pk.QD_MAX[i], lw=1)
    for a in ax[:2]:
        a.axhline(1, color="k", ls="--", lw=0.8)
        a.axhline(-1, color="k", ls="--", lw=0.8)
        a.set_ylim(-1.15, 1.15)
    ax[0].set_ylabel("q norm.", fontsize=8)
    ax[1].set_ylabel("q̇/q̇max", fontsize=8)
    vd = np.linalg.norm(df[["vxd", "vyd", "vzd"]].values, axis=1)
    v = np.linalg.norm(df[["vx", "vy", "vz"]].values, axis=1)
    ax[2].plot(t, vd, "k--", lw=1, label="‖v‖ desej.")
    ax[2].plot(t, v, color="tab:orange", lw=1, label="‖v‖ medida")
    a2 = ax[2].twinx()
    a2.plot(t, df.e_pos * 1e3, color="tab:purple", lw=1)
    a2.set_ylabel("‖e‖ [mm]", fontsize=8, color="tab:purple")
    ax[2].set_ylabel("‖v‖ [m/s]", fontsize=8)
    ax[2].legend(fontsize=7, loc="upper left")
    ax[3].plot(t, df.w, color="tab:blue", lw=1.2, label="w")
    a3 = ax[3].twinx()
    a3.plot(t, df.sigma_min, color="tab:red", lw=1, label="σmin")
    a3.set_ylabel("σmin", fontsize=8, color="tab:red")
    ax[3].set_ylabel("w", fontsize=8, color="tab:blue")
    ax[3].set_xlabel("tempo [s]", fontsize=8)
    for a in list(ax) + [a2, a3]:
        a.tick_params(labelsize=7)
        a.grid(alpha=0.3)
    fig.suptitle(titulo, fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    # mapeamento tempo -> coluna de pixel
    x0 = ax[3].transData.transform((t[0], 0))[0]
    x1 = ax[3].transData.transform((t[-1], 0))[0]
    topo = img.shape[0] - ax[0].get_window_extent().y1
    base = img.shape[0] - ax[3].get_window_extent().y0
    plt.close(fig)
    return img, (x0, x1, int(topo), int(base))


def video_lado_a_lado(nome, titulo=None, cenario3=None, largura_sim=960, largura_graf=800):
    df = pd.read_csv(os.path.join(RAIZ, "figuras", "dados", f"{nome}.csv"))
    titulo = titulo or TITULOS.get(nome, nome)
    cenario3 = nome.startswith("cenario3") if cenario3 is None else cenario3
    graf, (x0, x1, topo, base) = _painel(df, titulo, largura_graf)
    sim = PandaSim()
    ren = Renderizador(sim, largura_sim, ALT)
    for chave, (az, el, di, al) in CAMERAS.items():
        if nome.startswith(chave):
            ren.camera(azim=az, elev=el, dist=di, alvo=al)
    if cenario3:
        from cenarios.cenario3 import Garra, montar
        garra = Garra(montar(), lambda *a: None)
    saida = os.path.join(RAIZ, "figuras", f"video_{nome}.mp4")
    t_fim = df.t.values[-1]
    with imageio.get_writer(saida, fps=FPS, codec="libx264", quality=7,
                            macro_block_size=16) as w:
        for tf in np.arange(0, t_fim, 1 / FPS):
            k = int(np.searchsorted(df.t.values, tf))
            k = min(k, len(df) - 1)
            r = df.iloc[k]
            sim.set_q(np.array([r[f"q{i}"] for i in range(1, 8)]))
            sim.mover_alvo(np.array([r.xd, r.yd, r.zd]))
            if cenario3:
                garra(tf, sim)
                mujoco.mj_forward(sim.m, sim.d)
            frame_sim = ren.imagem()
            g = graf.copy()
            x = int(round(x0 + (x1 - x0) * tf / t_fim))
            g[topo:base, max(x - 1, 0):x + 2] = (220, 20, 60)
            quadro = np.concatenate([frame_sim, g], axis=1)
            altura = quadro.shape[0] - quadro.shape[0] % 16
            largura = quadro.shape[1] - quadro.shape[1] % 16
            w.append_data(quadro[:altura, :largura])
    print(f"vídeo salvo: {os.path.relpath(saida, RAIZ)}")
    return saida


if __name__ == "__main__":
    for n in sys.argv[1:] or ["cenario1"]:
        video_lado_a_lado(n)
