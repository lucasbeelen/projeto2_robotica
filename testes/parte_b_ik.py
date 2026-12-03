"""Parte B: ida e volta da IK, poses inalcançáveis, limites e múltiplas soluções."""
import os
import sys
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)
sys.stdout.reconfigure(encoding="utf-8")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cinematica import panda as pk

# pose de pegar a peça (mesma do cenário 3: garra inclinada 45° para a frente)
_c, _s = np.cos(-np.pi / 4), np.sin(-np.pi / 4)
R_HORIZ = (np.array([[_c, 0, _s], [0, 1, 0], [-_s, 0, _c]]) @ pk.fkine(pk.Q_HOME)[:3, :3]
           @ np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]))
P_PEGA = np.array([0.70, 0.0, 0.20])


def ida_e_volta(N=200, seed=1):
    rng = np.random.default_rng(seed)
    linhas = []
    t0 = time.time()
    for i in range(N):
        q = rng.uniform(pk.Q_MIN, pk.Q_MAX)
        T = pk.fkine(q)
        r = pk.ikine(T, q0=pk.Q_HOME, rng=rng)
        T2 = pk.fkine(r.q)
        linhas.append(dict(i=i, sucesso=r.sucesso, iteracoes=r.iteracoes, reinicios=r.reinicios,
                           iteracoes_total=r.iteracoes_total,
                           erro_pos_mm=np.linalg.norm(T2[:3, 3] - T[:3, 3]) * 1e3,
                           erro_ori_graus=np.degrees(pk.angulo_entre(T2[:3, :3], T[:3, :3])),
                           dist_q=np.linalg.norm(r.q - q), dentro_limites=pk.dentro_limites(r.q)))
    df = pd.DataFrame(linhas)
    df.to_csv(os.path.join(RAIZ, "figuras", "dados", "parte_b_ida_volta.csv"), index=False)
    print(f"== Ida e volta (N={N}, chute = HOME) em {time.time() - t0:.1f} s")
    print(f"  taxa de sucesso          : {100 * df.sucesso.mean():.1f} %")
    print(f"  erro máx (sucessos)      : {df[df.sucesso].erro_pos_mm.max():.2e} mm, "
          f"{df[df.sucesso].erro_ori_graus.max():.2e}°")
    print(f"  iterações (tentativa que convergiu) média / máx: {df.iteracoes.mean():.1f} / "
          f"{df.iteracoes.max()}")
    print(f"  iterações totais (incl. tentativas falhas) média: {df.iteracoes_total.mean():.1f}")
    print(f"  convergiu já a partir do HOME: {(df.reinicios == 0).sum()} de {N}; "
          f"precisou reiniciar de chute aleatório: {(df.reinicios > 0).sum()} "
          f"(máx. {df.reinicios.max()} reinícios)")
    print(f"  soluções dentro dos limites: {100 * df.dentro_limites.mean():.0f} %")
    print(f"  q* igual ao q original (dist<1e-3): {(df.dist_q < 1e-3).sum()} de {N} "
          f"(redundância: em geral a IK acha OUTRA solução para a mesma pose)")
    return df


def inalcancaveis():
    print("\n== Poses inalcançáveis")
    casos = [
        ("posição a 1,27 m do ombro", pk.montar_T(np.eye(3), np.array([1.2, 0.3, 0.6]))),
        ("TCP dentro da própria base (0, 0, 0,05), apontando para cima",
         pk.montar_T(np.eye(3), np.array([0.0, 0.0, 0.05]))),
    ]
    for nome, T in casos:
        r = pk.ikine(T, max_reinicios=10, rng=np.random.default_rng(0))
        if r.sucesso:
            print(f"  [{nome}] -> resolvida (q dentro dos limites: {pk.dentro_limites(r.q)})")
        else:
            print(f"  [{nome}] -> FALHA ACUSADA: {r.motivo}")
    try:
        pk.ikine(casos[0][1], levantar=True)
    except pk.IKInalcancavel as ex:
        print(f"  com levantar=True a mesma pose lança IKInalcancavel: {ex}")


def limites_de_junta(N=60, seed=5):
    """Poses geradas com uma junta além do limite."""
    print("\n== Limites de junta: poses geradas com uma junta ALÉM do limite")
    rng = np.random.default_rng(seed)
    achou, falhou, fora = 0, 0, 0
    for _ in range(N):
        q = rng.uniform(pk.Q_MIN, pk.Q_MAX)
        i = rng.integers(pk.N)
        q[i] = pk.Q_MAX[i] + 0.4 if rng.random() < 0.5 else pk.Q_MIN[i] - 0.4
        r = pk.ikine(pk.fkine(q), max_reinicios=5, rng=rng)
        fora += not pk.dentro_limites(r.q)
        if r.sucesso:
            achou += 1
        else:
            falhou += 1
    print(f"  {N} poses: {achou} resolvidas com OUTRA postura dentro dos limites, "
          f"{falhou} acusadas como falha, {fora} devolveram q fora dos limites")
    return fora == 0


def multiplas_solucoes():
    from simulacao.sim import PandaSim, Renderizador

    T = pk.montar_T(R_HORIZ, P_PEGA)
    sols = pk.ikine_solucoes(T, n_chutes=150, tol_dist=0.6, rng=np.random.default_rng(3))
    print(f"\n== Múltiplas soluções para pegar a peça em {P_PEGA} (garra a 45°): "
          f"{len(sols)} soluções distintas encontradas (mostrando até 4)")
    q_atual = pk.Q_HOME
    esc = pk.escolher_solucao(sols, q_atual)
    sols = sols[:4]
    if not any(np.allclose(esc, s) for s in sols):
        sols[-1] = esc
    sim = PandaSim()
    ren = Renderizador(sim, 640, 480)
    ren.camera(azim=60, elev=-15, dist=1.7, alvo=(0.4, 0.0, 0.3))
    fig, ax = plt.subplots(1, len(sols), figsize=(4.2 * len(sols), 3.8))
    ax = np.atleast_1d(ax)
    linhas = []
    for k, s in enumerate(sols):
        sim.set_q(s)
        Tsim = sim.T_tcp()
        e = np.linalg.norm(Tsim[:3, 3] - P_PEGA) * 1e3
        m = pk.manipulabilidade(pk.jacob0(s))
        escolhida = np.allclose(s, esc)
        cot = "cotovelo p/ cima" if pk.fkine_all(s)[4][2, 3] > pk.fkine_all(s)[2][2, 3] else "cotovelo p/ baixo"
        linhas.append((k + 1, s, e, m.w, escolhida, cot))
        ax[k].imshow(ren.imagem())
        ax[k].set_title(f"solução {k + 1}{' (ESCOLHIDA)' if escolhida else ''}\n"
                        f"{cot}, w={m.w:.3f}, ‖q−q_home‖={np.linalg.norm(s - q_atual):.2f}",
                        fontsize=9)
        ax[k].axis("off")
        print(f"  sol {k + 1}: q={np.round(s, 2)}  erro no MuJoCo={e:.2e} mm  w={m.w:.4f}  "
              f"{cot}{'  <- escolhida (mais próxima de q_atual=HOME)' if escolhida else ''}")
    fig.suptitle("Parte B — mesma pose do TCP (pegar a peça na impressora), soluções de IK distintas",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(RAIZ, "figuras", "parte_b_solucoes.png"), dpi=120)
    plt.close(fig)
    return linhas


if __name__ == "__main__":
    os.makedirs(os.path.join(RAIZ, "figuras", "dados"), exist_ok=True)
    df = ida_e_volta()
    inalcancaveis()
    limites_de_junta()
    multiplas_solucoes()
    sys.exit(0 if df.sucesso.mean() > 0.95 else 1)
