"""Trajetórias da ferramenta: posição, orientação e velocidades desejadas."""
import numpy as np

from cinematica.panda import log_so3


def perfil_trapezoidal(L, v_max, a_max):
    """Devolve a duração e a função s(t) -> (posição, velocidade)."""
    t_a = v_max / a_max
    if a_max * t_a ** 2 > L:  # não atinge v_max: perfil triangular
        t_a = np.sqrt(L / a_max)
        v_max = a_max * t_a
    t_c = (L - a_max * t_a ** 2) / v_max
    T = 2 * t_a + t_c

    def s(t):
        t = np.clip(t, 0, T)
        if t < t_a:
            return 0.5 * a_max * t ** 2, a_max * t
        if t < t_a + t_c:
            return 0.5 * a_max * t_a ** 2 + v_max * (t - t_a), v_max
        tr = T - t
        return L - 0.5 * a_max * tr ** 2, a_max * tr

    return T, s


def _exp_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


class Segmento:
    """Reta com rotação (SLERP) no mesmo perfil trapezoidal."""

    def __init__(self, p0, p1, R0, R1, v_max, a_max, w_max=0.6, alpha_max=1.5):
        self.p0, self.p1 = np.asarray(p0, float), np.asarray(p1, float)
        self.R0 = R0
        self.eixo_ang = log_so3(R1 @ R0.T)  # rotação na base
        L = np.linalg.norm(self.p1 - self.p0)
        ang = np.linalg.norm(self.eixo_ang)
        # duração: o mais lento entre translação e rotação
        T_l, _ = perfil_trapezoidal(L, v_max, a_max) if L > 1e-9 else (0.0, None)
        T_r, _ = perfil_trapezoidal(ang, w_max, alpha_max) if ang > 1e-9 else (0.0, None)
        if T_l >= T_r:
            self.T, s = perfil_trapezoidal(L, v_max, a_max) if L > 1e-9 else (0.0, None)
            self.sigma = (lambda t: tuple(np.array(s(t)) / L)) if L > 1e-9 else None
        else:
            self.T, s = perfil_trapezoidal(ang, w_max, alpha_max)
            self.sigma = lambda t: tuple(np.array(s(t)) / ang)

    def __call__(self, t):
        if self.sigma is None:
            sg, sgd = 1.0, 0.0
        else:
            sg, sgd = self.sigma(t)
        p = self.p0 + sg * (self.p1 - self.p0)
        v = sgd * (self.p1 - self.p0)
        R = _exp_so3(sg * self.eixo_ang) @ self.R0
        w = sgd * self.eixo_ang
        return p, R, v, w


class Pausa:
    def __init__(self, p, R, T):
        self.p, self.R, self.T = np.asarray(p, float), R, T

    def __call__(self, t):
        return self.p, self.R, np.zeros(3), np.zeros(3)


class Sequencia:
    """Encadeia segmentos."""

    def __init__(self, segmentos, nomes=None):
        self.segs = segmentos
        self.nomes = nomes or [f"seg{i}" for i in range(len(segmentos))]
        self.inicios = np.cumsum([0] + [s.T for s in segmentos[:-1]])
        self.T = float(sum(s.T for s in segmentos))

    def indice(self, t):
        i = int(np.searchsorted(self.inicios, t, side="right") - 1)
        return min(max(i, 0), len(self.segs) - 1)

    def __call__(self, t):
        i = self.indice(t)
        return self.segs[i](min(t - self.inicios[i], self.segs[i].T))
