"""Parte C: busca numérica de singularidades e teste de fronteira ou interna.

Anda 5 mm para os dois lados da direção perdida: se a IK resolve os dois, é interna.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
from scipy.optimize import least_squares

from cenarios.trajetorias import _exp_so3
from cinematica import panda as pk

Q4S = -(np.arctan(0.0825 / 0.316) + np.arctan(0.0825 / 0.384))
TOL = dict(xtol=1e-15, ftol=1e-15, gtol=1e-15)


def buscar(n=250, seed=0):
    rng = np.random.default_rng(seed)
    lo, hi = np.r_[pk.Q_MIN, -2 * np.ones(6)], np.r_[pk.Q_MAX, 2 * np.ones(6)]
    achadas = []
    for _ in range(n):
        u = rng.normal(size=6)
        z0 = np.r_[rng.uniform(pk.Q_MIN, pk.Q_MAX), u / np.linalg.norm(u)]
        r = least_squares(lambda z: np.r_[pk.jacob0(z[:7]).T @ z[7:], z[7:] @ z[7:] - 1],
                          z0, bounds=(lo, hi), **TOL)
        if r.cost < 1e-20:
            achadas.append(r.x[:7])
    return np.array(achadas)


def grupo(q, t=3e-3):
    if abs(q[4]) < t and abs(q[3] - Q4S) < t:
        return "A"
    if abs(abs(q[4]) - np.pi / 2) < t:
        return "D (q5 = ±π/2)"
    if abs(q[1]) < t:
        return "E (q2 = 0)"
    return "FORA DOS GRUPOS"


def alcanca(T, q0, rng, n=60):
    for k in range(n):
        x0 = q0 + 0.3 * rng.normal(size=7) if k < 25 else rng.uniform(-np.pi, np.pi, 7)
        r = least_squares(lambda z: pk.erro_pose(T, pk.fkine(z)), x0, xtol=1e-14, ftol=1e-14,
                          gtol=1e-14)
        if np.linalg.norm(r.fun) < 1e-7:
            return True
    return False


def lados(fixos, n=10, h=0.005, seed=1):
    rng = np.random.default_rng(seed)
    dois = um = 0
    for _ in range(n):
        q = rng.uniform(pk.Q_MIN, pk.Q_MAX)
        for i, v in fixos.items():
            q[i] = v
        u, T = np.linalg.svd(pk.jacob0(q))[0][:, -1], pk.fkine(q)
        ok = []
        for s in (h, -h):
            T2 = T.copy()
            T2[:3, 3] += s * u[:3]
            T2[:3, :3] = _exp_so3(s * u[3:]) @ T[:3, :3]
            ok.append(alcanca(T2, q, rng))
        dois, um = dois + all(ok), um + (ok[0] != ok[1])
    return dois, um


if __name__ == "__main__":
    achadas = buscar()
    print(f"{len(achadas)} singularidades encontradas dentro dos limites")
    nomes = [grupo(q) for q in achadas]
    for g in sorted(set(nomes)):
        print(f"  {g:18s} {nomes.count(g)}")
    print("\n5 mm na direção perdida: quantos dos 10 casos alcançam os dois lados / só um lado")
    for nome, fx in (("A", {3: Q4S, 4: 0.0}), ("A, mão alinhada", {3: Q4S, 4: 0.0, 5: 2.9571}),
                     ("B", {1: 0.0, 2: np.pi / 2, 4: 0.0}), ("C", {1: 0.0, 3: 0.0})):
        d, u = lados(fx)
        print(f"  {nome:18s} dois lados {d:2d}   só um lado {u:2d}", flush=True)
