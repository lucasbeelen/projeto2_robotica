"""Cinemática do Franka Emika Panda (7 juntas).

DH modificado (Craig): T = Rx(alpha) Tx(a) Rz(theta) Tz(d). Unidades no SI.
Base = link0 do MuJoCo. TCP no ponto entre os dedos.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Parâmetros (folha de dados Franka Emika Panda)
#                 a_{i-1}   d_i      alpha_{i-1}
DH_MOD = np.array([
    [0.0,      0.333,  0.0],
    [0.0,      0.0,   -np.pi / 2],
    [0.0,      0.316,  np.pi / 2],
    [0.0825,   0.0,    np.pi / 2],
    [-0.0825,  0.384, -np.pi / 2],
    [0.0,      0.0,    np.pi / 2],
    [0.088,    0.0,    np.pi / 2],
])
D_FLANGE = 0.107
HAND_YAW = -np.pi / 4
D_TCP = 0.1034

N = 7
Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_MAX = np.array([2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973])
QD_MAX = np.array([2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100])
TAU_MAX = np.array([87, 87, 87, 87, 12, 12, 12], dtype=float)

# Configuração de repouso (mesma do keyframe 'home' do modelo MuJoCo Menagerie)
Q_HOME = np.array([0.0, 0.0, 0.0, -np.pi / 2, 0.0, np.pi / 2, -np.pi / 4])

# Ponto do ombro (interseção dos eixos 1 e 2) e alcance máximo conservador do TCP
P_OMBRO = np.array([0.0, 0.0, 0.333])
ALCANCE_MAX = (np.hypot(0.316, 0.0825) + np.hypot(0.384, 0.0825)
               + 0.088 + D_FLANGE + D_TCP)


# Transformações elementares
def rotx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rotz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _T_mdh(a, d, alpha, theta):
    """Transformação entre dois frames."""
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    return np.array([
        [ct,      -st,      0.0,  a],
        [st * ca,  ct * ca, -sa, -sa * d],
        [st * sa,  ct * sa,  ca,  ca * d],
        [0.0,      0.0,     0.0,  1.0],
    ])


def _T_ferramenta(tcp=True):
    T = np.eye(4)
    T[:3, :3] = rotz(HAND_YAW)
    T[2, 3] = D_FLANGE  # Tz(0.107) antes de girar a mão
    if tcp:
        T = T @ _Tz(D_TCP)
    return T


def _Tz(d):
    T = np.eye(4)
    T[2, 3] = d
    return T


T_FERRAMENTA = _T_ferramenta(True)
T_FLANGE_MAO = _T_ferramenta(False)


# Cinemática direta
def fkine_all(q):
    """Lista com os frames 0 a 7 e o TCP."""
    q = np.asarray(q, dtype=float)
    Ts = [np.eye(4)]
    T = np.eye(4)
    for i in range(N):
        a, d, alpha = DH_MOD[i]
        T = T @ _T_mdh(a, d, alpha, q[i])
        Ts.append(T)
    Ts.append(T @ T_FERRAMENTA)
    return Ts


def fkine(q, tcp=True):
    """Pose 4x4 do TCP na base."""
    Ts = fkine_all(q)
    if tcp:
        return Ts[-1]
    return Ts[N] @ T_FLANGE_MAO


# Jacobiana geométrica
def jacob0(q):
    """Jacobiana geométrica 6x7 na base, linhas [v; w]."""
    Ts = fkine_all(q)
    p_e = Ts[-1][:3, 3]
    J = np.zeros((6, N))
    for i in range(N):
        z = Ts[i + 1][:3, 2]
        p = Ts[i + 1][:3, 3]
        J[:3, i] = np.cross(z, p_e - p)
        J[3:, i] = z
    return J


# Manipulabilidade
@dataclass
class Manip:
    w: float          # sqrt(det(J J^T))
    sigma: np.ndarray  # valores singulares (decrescentes)
    kappa: float      # sigma_max / sigma_min

    @property
    def sigma_min(self):
        return float(self.sigma[-1])


def manipulabilidade(J):
    s = np.linalg.svd(J, compute_uv=False)
    w = float(np.prod(s))  # = sqrt(det(J J^T)) para J de posto completo
    kappa = float(s[0] / s[-1]) if s[-1] > 1e-12 else np.inf
    return Manip(w=w, sigma=s, kappa=kappa)


# Erros de pose
def log_so3(R):
    """Vetor de rotação (eixo x ângulo) de R."""
    cos_t = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = np.arccos(cos_t)
    if th < 1e-9:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if np.pi - th < 1e-6:
        # perto de pi: eixo a partir da diagonal de (R + I)/2
        B = (R + np.eye(3)) / 2
        k = np.argmax(np.diag(B))
        eixo = B[:, k] / np.sqrt(B[k, k])
        return th * eixo / np.linalg.norm(eixo)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return th / (2 * np.sin(th)) * v


def erro_pose(T_d, T):
    """Erro [posição; orientação] na base."""
    e_p = T_d[:3, 3] - T[:3, 3]
    e_o = log_so3(T_d[:3, :3] @ T[:3, :3].T)
    return np.concatenate([e_p, e_o])


def angulo_entre(R1, R2):
    """Ângulo (rad) de R1^T R2."""
    R = R1.T @ R2
    sen = 0.5 * np.linalg.norm([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    cos = (np.trace(R) - 1) / 2
    return float(np.arctan2(sen, cos))


# Pseudo-inversas
def pinv(J):
    return np.linalg.pinv(J, rcond=1e-15)


def lambda_dls(sigma_min, eps=0.04, lam_max=0.04):
    """λ da DLS: 0 longe da singularidade, cresce até lam_max perto dela."""
    if sigma_min >= eps:
        return 0.0
    return float(np.sqrt((1 - (sigma_min / eps) ** 2)) * lam_max)


def dls(J, lam):
    m = J.shape[0]
    return J.T @ np.linalg.inv(J @ J.T + (lam ** 2) * np.eye(m))


# Cinemática inversa numérica (DLS iterativo)
class IKInalcancavel(Exception):
    """Pose que a IK não consegue resolver."""


@dataclass
class IKResultado:
    q: np.ndarray
    sucesso: bool
    iteracoes: int       # iterações da tentativa que convergiu
    erro_pos: float      # m
    erro_ang: float      # rad
    reinicios: int = 0
    iteracoes_total: int = 0  # somando as tentativas que falharam
    motivo: str = ""
    historico: list = field(default_factory=list)


def problema_da_pose(T_d, tol=1e-6):
    '''Diz o que há de errado na pose, ou "" se for válida.'''
    T_d = np.asarray(T_d, dtype=float)
    if T_d.shape != (4, 4) or not np.all(np.isfinite(T_d)):
        return "a matriz precisa ser 4x4 e sem NaN/infinito"
    R = T_d[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=tol):
        return "a parte 3x3 não é uma rotação (colunas não ortonormais)"
    if np.linalg.det(R) < 0:
        return "a parte 3x3 é um espelho (det = -1), nenhum robô alcança"
    if not np.allclose(T_d[3], [0, 0, 0, 1], atol=tol):
        return "a última linha precisa ser 0 0 0 1"
    return ""


def ikine(T_d, q0=None, tol_pos=1e-6, tol_ang=1e-5, max_iter=300,
          max_reinicios=20, lam=0.3, passo_max=0.3, q_ref=None, k_nulo=0.0,
          rng=None, levantar=False):
    """IK numérica por DLS iterativo, com λ proporcional ao erro.

    Respeita os limites de junta e reinicia de chutes aleatórios se não convergir.
    Se falhar, devolve sucesso=False e o motivo.
    """
    rng = np.random.default_rng() if rng is None else rng
    problema = problema_da_pose(T_d)
    if problema:
        if levantar:
            raise IKInalcancavel(problema)
        return IKResultado(q=np.full(N, np.nan), sucesso=False, iteracoes=0,
                           erro_pos=np.inf, erro_ang=np.inf, motivo="pose inválida: " + problema)
    p_d = T_d[:3, 3]
    if np.linalg.norm(p_d - P_OMBRO) > ALCANCE_MAX:
        msg = (f"posição a {np.linalg.norm(p_d - P_OMBRO):.3f} m do ombro, "
               f"alcance máximo {ALCANCE_MAX:.3f} m")
        if levantar:
            raise IKInalcancavel(msg)
        return IKResultado(q=np.full(N, np.nan), sucesso=False, iteracoes=0,
                           erro_pos=np.inf, erro_ang=np.inf, motivo="inalcançável: " + msg)

    q_ini = Q_HOME.copy() if q0 is None else np.clip(np.asarray(q0, float), Q_MIN, Q_MAX)
    melhor = None
    it_total = 0
    for r in range(max_reinicios + 1):
        q = q_ini.copy() if r == 0 else rng.uniform(Q_MIN, Q_MAX)
        for k in range(max_iter):
            T = fkine(q)
            e = erro_pose(T_d, T)
            ep, eo = np.linalg.norm(e[:3]), np.linalg.norm(e[3:])
            if melhor is None or ep + 0.1 * eo < melhor[1] + 0.1 * melhor[2]:
                melhor = (q.copy(), ep, eo)
            if ep < tol_pos and eo < tol_ang:
                return IKResultado(q=q, sucesso=True, iteracoes=k, erro_pos=ep,
                                   erro_ang=eo, reinicios=r, iteracoes_total=it_total + k)
            J = jacob0(q)
            dq = dls(J, lam * np.linalg.norm(e)) @ e
            if k_nulo > 0 and q_ref is not None:
                P = np.eye(N) - pinv(J) @ J
                dq += P @ (k_nulo * (q_ref - q))
            nrm = np.linalg.norm(dq)
            if nrm > passo_max:
                dq *= passo_max / nrm
            q = np.clip(q + dq, Q_MIN, Q_MAX)
        it_total += max_iter
    q_b, ep, eo = melhor
    msg = (f"não convergiu após {max_reinicios + 1} tentativas; melhor erro "
           f"{ep * 1e3:.2f} mm / {np.degrees(eo):.2f}° (pose provavelmente fora do "
           f"espaço de trabalho com essa orientação ou bloqueada por limite de junta)")
    if levantar:
        raise IKInalcancavel(msg)
    return IKResultado(q=q_b, sucesso=False, iteracoes=max_iter, erro_pos=ep,
                       erro_ang=eo, reinicios=max_reinicios, iteracoes_total=it_total,
                       motivo=msg)


def ikine_solucoes(T_d, n_chutes=60, tol_dist=0.3, rng=None):
    """Soluções distintas de IK, a partir de vários chutes."""
    rng = np.random.default_rng(0) if rng is None else rng
    sols = []
    for _ in range(n_chutes):
        r = ikine(T_d, q0=rng.uniform(Q_MIN, Q_MAX), max_reinicios=0, rng=rng)
        if not r.sucesso:
            continue
        if all(np.linalg.norm(r.q - s) > tol_dist for s in sols):
            sols.append(r.q)
    sols.sort(key=lambda s: np.linalg.norm(s - Q_HOME))
    return sols


def escolher_solucao(sols, q_atual, pesos=None):
    """Solução mais próxima da configuração atual."""
    pesos = np.ones(N) if pesos is None else pesos
    def custo(s):
        folga = np.min(np.minimum(s - Q_MIN, Q_MAX - s) / (Q_MAX - Q_MIN))
        return np.sqrt(np.sum(pesos * (s - q_atual) ** 2)) - 0.1 * folga
    return min(sols, key=custo)


# Utilidades
def quat_wxyz_para_R(qw, qx, qy, qz):
    n = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    qw, qx, qy, qz = qw / n, qx / n, qy / n, qz / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ])


def montar_T(R, p):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = p
    return T


def dentro_limites(q, margem=0.0):
    return bool(np.all(q >= Q_MIN + margem) and np.all(q <= Q_MAX - margem))
