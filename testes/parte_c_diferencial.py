"""Parte C: jacobiana, singularidades, mapas de w e elipsoides."""
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.stdout.reconfigure(encoding="utf-8")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm

from cinematica import panda as pk
from simulacao.sim import PandaSim, Renderizador, desenhar_seta

FIG = os.path.join(RAIZ, "figuras")
DAD = os.path.join(FIG, "dados")
PI = np.pi
# ângulo do cotovelo em que ombro, cotovelo e punho ficam colineares (braço esticado)
Q4_ESTICADO = -(np.arctan(0.0825 / 0.316) + np.arctan(0.0825 / 0.384))


def jacobiana_fd(q, h=1e-6):
    J = np.zeros((6, 7))
    for i in range(7):
        d = np.zeros(7)
        d[i] = h
        Tp, Tm = pk.fkine(q + d), pk.fkine(q - d)
        J[:3, i] = (Tp[:3, 3] - Tm[:3, 3]) / (2 * h)
        J[3:, i] = pk.log_so3(Tp[:3, :3] @ Tm[:3, :3].T) / (2 * h)
    return J


def validar_jacobiana():
    sim = PandaSim()
    rng = np.random.default_rng(11)
    linhas = []
    cfgs = [("home", pk.Q_HOME)] + [(f"aleatória {k + 1}", rng.uniform(pk.Q_MIN, pk.Q_MAX))
                                    for k in range(20)]
    for nome, q in cfgs:
        J = pk.jacob0(q)
        sim.set_q(q)
        linhas.append(dict(config=nome,
                           erro_fd=np.abs(J - jacobiana_fd(q)).max(),
                           erro_mujoco=np.abs(J - sim.jac_mujoco()).max()))
    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(DAD, "parte_c_jacobiana.csv"), index=False)
    print("== 1. Jacobiana geométrica (base, [v; w]) — 21 configurações")
    print(f"  máx |J - J_diferenças_finitas| = {df.erro_fd.max():.2e}")
    print(f"  máx |J - J_MuJoCo (mj_jacSite)| = {df.erro_mujoco.max():.2e}")
    return df


FAMILIAS = {
    "A": dict(nome="Braço esticado (fronteira)",
              condicao=f"q4 = q4* = {Q4_ESTICADO:.4f} rad  e  q5 = 0  "
                       "(se ainda q6 = 2,957: TCP no alcance máximo, J_v também singular)",
              fixar=lambda q, rng: (q.__setitem__(3, Q4_ESTICADO), q.__setitem__(4, 0.0)),
              exemplo=np.array([-1.2, 1.0, 0.0, Q4_ESTICADO, 0.0, 2.9571, 0.0]),
              # câmera perpendicular ao plano do braço (azimute = q1 + 90°)
              camera=dict(azim=np.degrees(-1.2) + 90, elev=-8, dist=2.0, alvo=(0.15, -0.4, 0.55))),
    "B": dict(nome="Ombro no plano do braço (interna)",
              condicao="q2 = 0,  q3 = ±π/2  e  q5 = 0",
              fixar=lambda q, rng: (q.__setitem__(1, 0.0),
                                    q.__setitem__(2, PI / 2 * np.sign(rng.uniform(-1, 1))),
                                    q.__setitem__(4, 0.0)),
              exemplo=np.array([0.0, 0.0, PI / 2, -1.6, 0.0, 1.6, 0.0]),
              camera=dict(azim=0, elev=-8, dist=1.8, alvo=(0.0, 0.25, 0.5))),
    "C": dict(nome="Ombro e cotovelo em zero (interna, fora dos limites)",
              condicao="q2 = 0  e  q4 = 0   (q4 = 0 > q4_max = -0,0698)",
              fixar=lambda q, rng: (q.__setitem__(1, 0.0), q.__setitem__(3, 0.0)),
              exemplo=None),
}


def singularidades():
    print("\n== 2. Singularidades (2000 configurações aleatórias por família)")
    rng = np.random.default_rng(7)
    sim = PandaSim()
    ren = Renderizador(sim, 800, 600)
    linhas = []
    for k, f in FAMILIAS.items():
        s = []
        for _ in range(2000):
            q = rng.uniform(pk.Q_MIN, pk.Q_MAX)
            f["fixar"](q, rng)
            s.append(np.linalg.svd(pk.jacob0(q), compute_uv=False)[-1])
        s = np.array(s)
        print(f"  {k} — {f['nome']}: {f['condicao']}\n      σmin máx na família = {s.max():.1e}")
        linhas.append(dict(familia=k, nome=f["nome"], condicao=f["condicao"], sigma_min_max=s.max()))
        if f["exemplo"] is None:
            continue
        q = f["exemplo"]
        U, S, _ = np.linalg.svd(pk.jacob0(q))
        u = U[:, -1]
        Ts = pk.fkine_all(q)
        print(f"      exemplo q = {np.round(q, 3)}  σ = {np.round(S, 3)}")
        print(f"      direção perdida u_min = [v: {np.round(u[:3], 3)} | w: {np.round(u[3:], 3)}]")
        if k == "A":
            r = Ts[6][:3, 3] - Ts[1][:3, 3]
            print(f"      direção ombro→punho = {np.round(r / np.linalg.norm(r), 3)}  "
                  f"(|ombro-punho| = {np.linalg.norm(r):.4f} m = máximo possível)")
        sim.set_q(q)
        p = sim.T_tcp()[:3, 3]
        dv = u[:3] / max(np.linalg.norm(u[:3]), 1e-9)
        ren.camera(**f["camera"])
        img = desenhar_seta(ren, p, p + 0.30 * dv, largura=0.02)
        plt.imsave(os.path.join(FIG, f"parte_c_singularidade_{k}.png"), img)
    pd.DataFrame(linhas).to_csv(os.path.join(DAD, "parte_c_singularidades.csv"), index=False)


def mapa(ax, q_base, i, j, ni, nj, titulo, marcas):
    a = np.linspace(pk.Q_MIN[i], pk.Q_MAX[i], ni)
    b = np.linspace(pk.Q_MIN[j], pk.Q_MAX[j], nj)
    W = np.zeros((nj, ni))
    for c, va in enumerate(a):
        for r, vb in enumerate(b):
            q = q_base.copy()
            q[i], q[j] = va, vb
            W[r, c] = pk.manipulabilidade(pk.jacob0(q)).w
    im = ax.pcolormesh(a, b, np.maximum(W, 1e-5), norm=LogNorm(vmin=1e-4, vmax=W.max()),
                       cmap="viridis", shading="auto")
    for (x, y, rot) in marcas:
        ax.plot(x, y, "rx", ms=12, mew=3)
        ax.annotate(rot, (x, y), xytext=(6, 6), textcoords="offset points", color="red",
                    fontsize=9, fontweight="bold")
    ax.set_xlabel(f"q{i + 1} [rad]")
    ax.set_ylabel(f"q{j + 1} [rad]")
    ax.set_title(titulo, fontsize=10)
    return im, (a, b, W)


def mapas_w():
    print("\n== 3. Mapas de manipulabilidade")
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.6))
    qA = np.array([0.0, 0.5, 0.0, 0.0, 0.0, 1.4, 0.0])
    im, (a, b, W) = mapa(ax[0], qA, 3, 4, 160, 160,
                         "w(q4, q5) — demais: q1=0, q2=0,5, q3=0, q6=1,4, q7=0",
                         [(Q4_ESTICADO, 0.0, "A"), (-0.4284, -PI / 2, "A'"), (-0.4284, PI / 2, "A'")])
    fig.colorbar(im, ax=ax[0], label="w = √det(JJᵀ)  (escala log)")
    np.savez(os.path.join(DAD, "parte_c_mapa_q4q5.npz"), q4=a, q5=b, w=W, q_base=qA)
    qB = np.array([0.0, 0.0, 0.0, -1.6, 0.0, 1.6, 0.0])
    im, (a2, b2, W2) = mapa(ax[1], qB, 1, 2, 160, 160,
                            "w(q2, q3) — demais: q1=0, q4=−1,6, q5=0, q6=1,6, q7=0",
                            [(0.0, PI / 2, "B"), (0.0, -PI / 2, "B")])
    fig.colorbar(im, ax=ax[1], label="w (escala log)")
    np.savez(os.path.join(DAD, "parte_c_mapa_q2q3.npz"), q2=a2, q3=b2, w=W2, q_base=qB)
    fig.suptitle("Parte C — mapas de manipulabilidade (× = singularidades da análise)", fontsize=12)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "parte_c_mapa_w.png"), dpi=130)
    plt.close(fig)
    print("  mapa (q4,q5): mínimos em A e em A' (q5 = ±π/2, q4 ≈ -0,428)")
    print(f"  mapa (q4,q5): w mín = {W.min():.2e} em q4={a[np.argmin(W) % 160]:.3f}, "
          f"q5={b[np.argmin(W) // 160]:.3f}  (previsto A: q4={Q4_ESTICADO:.3f}, q5=0)")


def elipsoides():
    print("\n== 4. Elipsoides de manipulabilidade (velocidade linear)")
    cfgs = [
        # home: maior w e σmin, menor κ das três
        ("bem condicionada (home)", pk.Q_HOME.copy()),
        # mesma postura da terceira, com o cotovelo mais dobrado (q4 = -1,1)
        ("intermediária", np.array([0.0, 0.5, 0.0, -1.1, 0.0, 2.9571, 0.0])),
        # família A com a mão alinhada (q6 = 2,957): TCP no alcance máximo -> J_v singular
        ("perto da singularidade (alcance máx.)",
         np.array([0.0, 0.5, 0.0, Q4_ESTICADO + 0.05, 0.0, 2.9571, 0.0])),
    ]
    fig = plt.figure(figsize=(16, 5.6))
    linhas = []
    u, v = np.mgrid[0:2 * PI:40j, 0:PI:20j]
    esfera = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)])
    for k, (nome, q) in enumerate(cfgs):
        J = pk.jacob0(q)
        m = pk.manipulabilidade(J)
        mv = pk.manipulabilidade(J[:3])
        vals, vecs = np.linalg.eigh(J[:3] @ J[:3].T)
        eixos = np.sqrt(np.maximum(vals, 0))
        Ts = pk.fkine_all(q)
        pts = np.array([T[:3, 3] for T in Ts])
        p = pts[-1]
        esc = 0.25
        E = (vecs @ np.diag(eixos) @ esfera.reshape(3, -1)).reshape(esfera.shape) * esc
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "o-", color="k", lw=2, ms=3, label="robô (frames)")
        ax.plot_surface(p[0] + E[0], p[1] + E[1], p[2] + E[2], color="tab:orange", alpha=0.45,
                        linewidth=0)
        ax.set_xlim(-0.2, 1.0)
        ax.set_ylim(-0.6, 0.6)
        ax.set_zlim(0, 1.2)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z [m]")
        ax.view_init(elev=15, azim=-60)
        ax.set_title(f"{nome}\nw={m.w:.4f}  κ={m.kappa:.1f}  σmin={m.sigma_min:.4f}\n"
                     f"semi-eixos lin.: {np.round(eixos[::-1], 3)} m/s por rad/s", fontsize=9)
        linhas.append(dict(config=nome, **{f"q{i + 1}": q[i] for i in range(7)}, w=m.w,
                           kappa=m.kappa, sigma_min=m.sigma_min, w_lin=mv.w, kappa_lin=mv.kappa,
                           eixos_lin=str(np.round(eixos[::-1], 4))))
        print(f"  {nome:28s} w={m.w:.4f} κ={m.kappa:7.1f} σmin={m.sigma_min:.4f} | "
              f"linear: w={mv.w:.4f} κ={mv.kappa:.1f}")
    fig.suptitle("Parte C — elipsoides de manipulabilidade de velocidade linear "
                 "(mesma escala nos três: 0,25 m por m/s)", fontsize=12, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(FIG, "parte_c_elipsoides.png"), dpi=130)
    plt.close(fig)
    pd.DataFrame(linhas).to_csv(os.path.join(DAD, "parte_c_elipsoides.csv"), index=False)


if __name__ == "__main__":
    os.makedirs(DAD, exist_ok=True)
    df = validar_jacobiana()
    singularidades()
    mapas_w()
    elipsoides()
    sys.exit(0 if df.erro_fd.max() < 1e-6 else 1)
