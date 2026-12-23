"""Mesh and polygon helpers of the face rig (numpy, metres)."""
from __future__ import annotations

import numpy as np


def rigid(a: np.ndarray, b: np.ndarray, w: np.ndarray | None = None, scale: bool = False):
    """Least-squares (R, t) with b ~ a @ R.T + t; with `scale`, (R, t, s) with b ~ s * a @ R.T + t."""
    w = np.ones(len(a)) if w is None else np.asarray(w, float)
    a0, b0 = (w[:, None] * a).sum(0) / w.sum(), (w[:, None] * b).sum(0) / w.sum()
    U, S, Vt = np.linalg.svd((w[:, None] * (b - b0)).T @ (a - a0))
    D = np.array([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ np.diag(D) @ Vt
    if not scale:
        return R, b0 - R @ a0
    s = (S * D).sum() / (w[:, None] * (a - a0) ** 2).sum()
    return R, b0 - s * R @ a0, s


def rigid_inliers(a: np.ndarray, b: np.ndarray, floor: float, k: float = 2.5, rounds: int = 6):
    """`rigid` refitted on the pairs within max(floor, k * median residual). -> R, t, residuals of all pairs."""
    ok = np.ones(len(a), bool)
    for _ in range(rounds):
        R, t = rigid(a[ok], b[ok])
        e = np.linalg.norm(a @ R.T + t - b, axis=1)
        ok = e < max(floor, k * np.median(e))
    return R, t, e


def smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def face_cross(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    return np.cross(V[..., F[:, 1], :] - V[..., F[:, 0], :], V[..., F[:, 2], :] - V[..., F[:, 0], :])


def face_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    return 0.5 * np.linalg.norm(face_cross(V, F), axis=-1)


def normalized(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), eps)


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n, f = np.zeros_like(V), face_cross(V, F)
    for k in range(3):
        np.add.at(n, F[:, k], f)
    return normalized(n)


def submesh(n_verts: int, F: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The kept faces with their own vertex numbering. -> (vertex indices, faces)"""
    F = F[keep]
    used = np.unique(F)
    new = np.full(n_verts, -1)
    new[used] = np.arange(len(used))
    return used, new[F]


def face_frames(V: np.ndarray, F: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """[N, 3, 3] rotations (columns: first edge, in-plane, normal) of the listed faces."""
    a, b, c = (V[F[faces, k]] for k in range(3))
    n = normalized(np.cross(b - a, c - a))
    u = normalized(b - a)
    return np.stack([u, np.cross(n, u), n], 2)


def sample_surface(V: np.ndarray, F: np.ndarray, area: np.ndarray, spacing: float):
    """Even samples, `area` / spacing^2 per face: systematic over the faces in spatial order and an R2 sequence inside
    each, so few holes and few clumps. -> points, face of each, barycentrics"""
    fc = V[F].mean(1)
    q = np.floor((fc - fc.min(0)) / 0.004).astype(int)
    order = np.lexsort((np.where(q[:, 1] % 2, -q[:, 0], q[:, 0]), q[:, 1]))
    cum = np.r_[0, np.cumsum(area[order])] / spacing ** 2
    fi = np.repeat(order, np.diff(np.floor(cum + 0.37)).astype(int))
    k = np.arange(len(fi))
    r1, r2 = (0.5 + k * 0.7548776662) % 1, (0.5 + k * 0.5698402910) % 1
    s = np.sqrt(r1)
    bary = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    return np.einsum("nk,nkj->nj", bary, V[F[fi]]), fi, bary


def in_polygon(P: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """bool per 2D point (even-odd rule)."""
    x, y = P[:, 0], P[:, 1]
    inside = np.zeros(len(P), bool)
    for a, b in zip(poly, np.roll(poly, 1, axis=0)):
        inside ^= ((a[1] > y) != (b[1] > y)) & (x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1] + 1e-12) + a[0])
    return inside


def nearest_on_polygon(Q: np.ndarray, poly: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest point on a closed 2D polygon, its edge's outward normal, and the distance."""
    dist = np.full(len(Q), np.inf)
    P, N, centre = np.zeros((len(Q), 2)), np.zeros((len(Q), 2)), poly.mean(0)
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        ab = b - a
        p = a + np.clip((Q - a) @ ab / (ab @ ab), 0, 1)[:, None] * ab
        n = np.array([ab[1], -ab[0]]) / np.linalg.norm(ab)
        n = n if n @ (a - centre) > 0 else -n
        d = np.linalg.norm(Q - p, axis=1)
        k = d < dist
        dist[k], P[k], N[k] = d[k], p[k], n
    return P, N, dist


def front_cap(centre: np.ndarray, radius: float, n: int = 24) -> tuple[np.ndarray, np.ndarray]:
    """The front (+Z) part of a sphere, down to 99 degrees off its pole."""
    th, ph = np.linspace(0, np.pi * 0.55, n // 2), np.linspace(0, 2 * np.pi, n, endpoint=False)
    V = [[0, 0, 1.0]] + [[np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)] for t in th[1:] for p in ph]
    F = [[0, 1 + i, 1 + (i + 1) % n] for i in range(n)]
    for a in range(len(th) - 2):
        for i in range(n):
            p, q = 1 + a * n + i, 1 + a * n + (i + 1) % n
            F += [[p, p + n, q + n], [p, q + n, q]]
    return centre + radius * np.array(V), np.array(F)
