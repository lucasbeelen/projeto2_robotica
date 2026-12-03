"""Funções usadas pelos três cenários."""
import argparse
import os
import sys
import time

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if RAIZ not in sys.path:
    sys.path.insert(0, RAIZ)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

FIG = os.path.join(RAIZ, "figuras")
DAD = os.path.join(FIG, "dados")
os.makedirs(DAD, exist_ok=True)


def argumentos(descricao):
    ap = argparse.ArgumentParser(description=descricao)
    ap.add_argument("--ver", action="store_true",
                    help="abre o visualizador do MuJoCo e roda em tempo real")
    ap.add_argument("--video", action="store_true",
                    help="gera também o vídeo lado a lado (simulação + gráfico) em figuras/")
    return ap.parse_args()


class VisorAoVivo:
    """Visualizador do MuJoCo em tempo real."""

    def __init__(self, sim, ativo):
        self.v = None
        if ativo:
            import mujoco.viewer
            self.v = mujoco.viewer.launch_passive(sim.m, sim.d)
            self.v.cam.azimuth, self.v.cam.elevation, self.v.cam.distance = 35, -20, 2.0
            self.v.cam.lookat[:] = (0.4, 0.15, 0.2)
            self.t0 = None

    def __call__(self, t, sim):
        if self.v is None or int(round(t / sim.dt)) % 8:
            return
        if self.t0 is None:
            self.t0 = time.perf_counter() - t
        espera = (self.t0 + t) - time.perf_counter()
        if espera > 0:
            time.sleep(espera)
        self.v.sync()

    def fechar(self):
        if self.v is not None:
            time.sleep(1.0)
            self.v.close()


def salvar(df, nome):
    caminho = os.path.join(DAD, f"{nome}.csv")
    df.to_csv(caminho, index=False, float_format="%.6g")
    return caminho


def resumo(df, nome):
    import numpy as np
    from cinematica import panda as pk

    qd = df[[f"qd{i}" for i in range(1, 8)]].values
    qcru = df[[f"qdcru{i}" for i in range(1, 8)]].values
    q = df[[f"q{i}" for i in range(1, 8)]].values
    v = np.linalg.norm(df[["vx", "vy", "vz"]].values, axis=1)
    vd = np.linalg.norm(df[["vxd", "vyd", "vzd"]].values, axis=1)
    print(f"--- {nome}")
    print(f"  duração                        : {df.t.iloc[-1]:.2f} s")
    print(f"  erro de posição  máx / final   : {df.e_pos.max() * 1e3:.2f} / "
          f"{df.e_pos.iloc[-1] * 1e3:.2f} mm   (RMS {np.sqrt(np.mean(df.e_pos ** 2)) * 1e3:.2f} mm)")
    print(f"  erro de orientação máx         : {np.degrees(df.e_ori.max()):.3f}°")
    print(f"  erro de velocidade ‖v‖ máx     : {np.abs(v - vd).max() * 1e3:.1f} mm/s")
    print(f"  |q̇| medido / limite (máx)      : {np.max(np.abs(qd) / pk.QD_MAX):.2f}")
    print(f"  |q̇| CRU pedido pela lei (máx)  : {np.abs(qcru).max():.2f} rad/s")
    folga = np.min(np.minimum(q - pk.Q_MIN, pk.Q_MAX - q))
    print(f"  menor folga até limite de pos. : {folga:.3f} rad")
    print(f"  w mín / σmin mín               : {df.w.min():.4f} / {df.sigma_min.min():.2e}")
    print(f"  passos com escalonamento de q̇  : {(df.escala < 0.999).mean() * 100:.1f} %  "
          f"(fator mín {df.escala.min():.3f})")
    print(f"  passos com freio de limite pos.: {df.lim_pos.mean() * 100:.1f} %")
