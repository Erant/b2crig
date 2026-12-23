"""Splats as {PLY field: array}: moments, and cutting splats along planes so that no splat spans a line."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from plyfile import PlyData
from scipy.special import ndtr

from ..export.gltf import write_ply  # noqa: F401  (re-exported: the one PLY writer)
from ..rig import joint_split as JS

SH_C0 = 0.28209479


def load(path: str | Path) -> dict:
    v = PlyData.read(str(path))["vertex"].data
    return {n: np.array(v[n]) for n in v.dtype.names}


def take(f: dict, idx) -> dict:
    return {k: v[idx] for k, v in f.items()}


def concat(parts: list[dict]) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def count(f: dict) -> int:
    return len(f["x"])


def xyz(f: dict) -> np.ndarray:
    return np.stack([f[k] for k in "xyz"], 1).astype(float)


def set_xyz(f: dict, X: np.ndarray) -> None:
    for i, k in enumerate("xyz"):
        f[k] = X[:, i].astype(np.float32)


def rgb(f: dict, idx=slice(None)) -> np.ndarray:
    return 0.5 + SH_C0 * np.stack([f[f"f_dc_{j}"][idx] for j in range(3)], 1)


def set_rgb(f: dict, col: np.ndarray, idx=slice(None)) -> None:
    for j in range(3):
        f[f"f_dc_{j}"][idx] = (col[..., j] - 0.5) / SH_C0


def rest_keys(f: dict) -> list[str]:
    return [k for k in f if k.startswith("f_rest_")]


def logit(p):
    return np.log(p / (1 - p))


def moments(f: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Means [N, 3], covariances [N, 3, 3], opacities [N]."""
    C = JS._cov(np.stack([f[f"scale_{i}"] for i in range(3)], 1).astype(float),
                np.stack([f[f"rot_{i}"] for i in range(4)], 1).astype(float))
    return xyz(f), C, 1 / (1 + np.exp(-f["opacity"].astype(float)))


def with_moments(f: dict, X: np.ndarray, C: np.ndarray, o: np.ndarray) -> dict:
    scale, quat = JS._decompose(C)
    g = {k: v.copy() for k, v in f.items()}
    set_xyz(g, X)
    for i in range(3):
        g[f"scale_{i}"] = scale[:, i].astype(np.float32)
    for i in range(4):
        g[f"rot_{i}"] = quat[:, i].astype(np.float32)
    g["opacity"] = logit(np.clip(o, 1e-4, 0.99)).astype(np.float32)
    return g


def truncate(X, C, o, P, N, sign: float):
    """Each Gaussian cut off at its plane (point P, unit normal N), keeping the `sign` side: the moments of what is
    left, the opacity that keeps its mass, and the fraction of the mass kept."""
    t = ((X - P) * N).sum(1)
    CN = np.einsum("nij,nj->ni", C, N)
    s2 = (CN * N).sum(1)
    s = np.sqrt(s2)
    a = -sign * t / s
    mass = 1 - ndtr(a)
    lam = JS.PHI(a) / np.maximum(mass, 1e-9)
    mean = sign * (sign * t + s * lam)
    var = np.maximum(s2 * (1 + a * lam - lam * lam), s2 * 1e-3)
    Xc = X + CN / s2[:, None] * (mean - t)[:, None]
    Cc = C - np.einsum("ni,nj->nij", CN, CN) / s2[:, None, None] * (1 - var / s2)[:, None, None]
    oc = o * mass * np.sqrt(np.linalg.det(C) / np.maximum(np.linalg.det(Cc), 1e-40))
    return Xc, Cc, oc, mass


def cut(f: dict, idx: np.ndarray, P: np.ndarray, N: np.ndarray, min_mass: float = 0.03) -> tuple[dict, np.ndarray]:
    """Replace the splats `idx` by their two halves at their planes (halves under `min_mass` are left out, a splat on
    one side stays whole), each trimmed once more for its spill. -> fields, side (+1 / -1, 0 = not cut)"""
    g = take(f, idx)
    X, C, o = moments(g)
    keep = np.ones(count(f), bool)
    keep[idx] = False
    parts, side = [take(f, keep)], [np.zeros(int(keep.sum()))]
    for sign in (1.0, -1.0):
        Xc, Cc, oc, mass = truncate(X, C, o, P, N, sign)
        Xc, Cc, oc, _ = truncate(Xc, Cc, oc, P, N, sign)
        oc = np.minimum(oc, 0.99)
        whole = mass > 1 - min_mass
        Xc[whole], Cc[whole], oc[whole] = X[whole], C[whole], o[whole]
        k = mass >= min_mass
        parts.append(with_moments(take(g, k), Xc[k], Cc[k], oc[k]))
        side.append(np.full(int(k.sum()), sign))
    return concat(parts), np.concatenate(side)
