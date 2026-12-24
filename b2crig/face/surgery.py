"""The delivered splats made separable: none spans the line between the lips or an eye's contour any more, and those of
the lips and eyeballs carry their own labels."""
from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from . import anatomy as A
from . import geometry as G
from . import splats as S
from .rig import FaceRig

REACH = 2.5   # a splat is cut when it comes within this many of its own standard deviations of the line


def is_face(f: dict) -> np.ndarray:
    return np.isin(f["seg_label"], A.FACE_LABELS)


def separate(f: dict, rig: FaceRig, log=print) -> dict:
    f = dict(f, seg_label=np.rint(f["seg_label"]))
    f.setdefault("seg_conf", np.ones(S.count(f), np.float32))
    n = S.count(f)
    _name_background(f)
    f = _eyes(_lips(f, rig), rig)
    log(f"  cut along lips and lids: {n} -> {S.count(f)} splats")
    return f


def _name_background(f: dict) -> None:
    """Sapiens' background label is this package's HEAD_RIGID: a hand's splats that carry it would ride on the skull.
    They take the label of the nearest named splat."""
    X, none = S.xyz(f), f["seg_label"] == A.HEAD_RIGID
    if none.any() and not none.all():
        f["seg_label"][none] = f["seg_label"][~none][cKDTree(X[~none]).query(X[none])[1]]


def _lips(f: dict, rig: FaceRig) -> dict:
    x0, x1 = rig.corners
    behind = lambda X: X[:, 2] - rig.seam_z(X[:, 0])
    X = S.xyz(f)
    mouth = is_face(f) & (X[:, 0] > x0 - 0.002) & (X[:, 0] < x1 + 0.002) & (behind(X) < 0.03) & (behind(X) > -0.11)
    # what the delivered splat holds inside the closed mouth is noise
    f = S.take(f, ~(mouth & (np.abs(X[:, 1] - rig.seam_y(X[:, 0])) < 0.014) & (behind(X) < -0.009)))

    X, C, _ = S.moments(f)
    mouth = is_face(f) & (X[:, 0] > x0 - 0.002) & (X[:, 0] < x1 + 0.002) & (behind(X) < 0.03) & (behind(X) > -0.11)
    y = rig.seam_y(X[:, 0])
    k = np.nonzero(mouth & (np.abs(X[:, 1] - y) < REACH * np.sqrt(C[:, 1, 1])))[0]
    slope = np.interp(X[k, 0], rig.seam[:, 0], np.gradient(rig.seam[:, 1], rig.seam[:, 0]))
    normal = G.normalized(np.stack([-slope, np.ones(len(k)), np.zeros(len(k))], 1))
    f, side = S.cut(f, k, np.stack([X[k, 0], y[k], X[k, 2]], 1), normal)

    # deep splats beside the mouth must not reach across its opening: keep their outer part only
    f["_side"] = side
    for x, sign in ((x0 - 0.001, -1.0), (x1 + 0.001, 1.0)):
        X, C, _ = S.moments(f)
        out = sign * (X[:, 0] - x)
        k = np.nonzero(is_face(f) & (out > 0) & (out < REACH * np.sqrt(C[:, 0, 0])) & (np.abs(X[:, 1] - rig.mouth_centre[1]) < 0.035)
                       & (behind(X) < -0.003) & (behind(X) > -0.11))[0]
        P = X[k].copy()
        P[:, 0] = x
        f, part = S.cut(f, k, P, np.tile([sign, 0.0, 0.0], (len(k), 1)))
        f = S.take(f, part != -1.0)
    side, X = f.pop("_side"), S.xyz(f)
    lips = is_face(f) & (np.linalg.norm(X - rig.mouth_centre, axis=1) < 0.043) & (X[:, 2] > rig.mouth_centre[2] - 0.035)
    upper = np.where(side != 0, side > 0, X[:, 1] > rig.seam_y(X[:, 0]))
    f["seg_label"][lips] = np.where(upper[lips], A.LIP_UPPER, A.LIP_LOWER)
    f["seg_conf"][lips] = 1.0
    return f


def _eyes(f: dict, rig: FaceRig) -> dict:
    for s in A.SIDES:
        contour = rig.eye_contour(s)
        near = lambda X: np.abs(X[:, 2] - contour[:, 2].mean()) < 0.022
        X, C, _ = S.moments(f)
        P, N, d = G.nearest_on_polygon(X[:, :2], contour[:, :2])
        sigma = np.sqrt(np.einsum("ni,nij,nj->n", N, C[:, :2, :2], N))
        k = np.nonzero(is_face(f) & near(X) & (d < REACH * sigma) & (d < 0.02))[0]
        f, side = S.cut(f, k, np.c_[P[k], X[k, 2]], np.c_[N[k], np.zeros(len(k))])
        X = S.xyz(f)
        inside = np.where(side != 0, side < 0, G.in_polygon(X[:, :2], contour[:, :2])) & is_face(f) & near(X)
        f["seg_label"][inside] = A.EYE_LABEL[s]
        f["seg_conf"][inside] = 1.0
    return f
