"""The seeded face made to look like the delivered one again: deep splats that would show through the open mouth or eyes
removed or bound to a rigid part, then opacity and colour refitted to the delivered splat's own renders with the geometry
frozen."""
from __future__ import annotations

import shutil

import numpy as np
from scipy.spatial import cKDTree

from ..cameras import Intrinsics, circular_orbit
from . import anatomy as A
from . import splats as S
from .register import face_centre
from .rig import FaceRig
from .seeds import LINING_COLOUR
from .workspace import FaceDir, render, run_b2ctrain, write_dataset

LENS = Intrinsics(720, 880, 2100.0, 2100.0, 360.0, 440.0)
VIEWS = [(float(az), el) for el in (-30, -15, 0, 15, 30) for az in np.linspace(-60, 60, 13) + (el % 2) * 3]
ROUNDS = 6                 # the frozen splats are put back this often
OPACITY_ROUNDS = 4         # the last ones move colour only
REFIT_RADIUS = 0.13        # metres from the nose: outside, the delivered splat is kept as it was
FROZEN_GEOMETRY = [
    "--lr-mean", "1e-12", "--lr-mean-end", "1e-12", "--mean-noise-weight", "0", "--lr-scale", "1e-12",
    "--lr-rotation", "1e-12", "--opac-decay", "0", "--refine-every", "1000000", "--growth-stop-iter", "0", "--split-at-screen-size", "0",
    "--lr-coeffs-dc", "0.003", "--lr-coeffs-sh-scale", "20"]


def is_appearance(k: str) -> bool:
    return k == "opacity" or k.startswith("f_")


def clear_openings(f: dict, rig: FaceRig, log=print) -> dict:
    """Deep volumetric splats of the delivered face, which the closed mouth and open eyes used to hide."""
    n, mid = S.count(f), rig.mouth_centre
    depth_of = lambda X: rig.skin_depth(X, rig.landmarks[A.NOSE_TIP], 0.12, 6, 1e-3, exclude=rig.eye_verts)
    # behind the lips and the eyes
    X = S.xyz(f)
    zone = rig.mouth_ellipse(X) < 1
    for s in A.SIDES:
        zone |= rig.eye_distance(X, s) < 0.0072
    own = (A.HAIR, A.UPPER_CLOTHING, A.MOUTH_LOWER, A.MOUTH_UPPER, A.SOCKET, *A.EYE_LABEL.values(), A.LID)
    f = S.take(f, ~(zone & (depth_of(X) > 0.007) & ~np.isin(f["seg_label"], own) & (X[:, 2] > mid[2] - 0.11)))
    # behind the opaque layer around the lips
    X = S.xyz(f)
    f = S.take(f, ~((f["anchored"] == 0) & np.isin(f["seg_label"], (A.HEAD_RIGID, A.FACE, A.LIP_LOWER, A.LIP_UPPER, A.MOUTH_LOWER))
                    & (depth_of(X) > 0.0035) & (rig.mouth_ellipse(X, 1.6) < 1) & (X[:, 2] > mid[2] - 0.075)
                    & (X[:, 1] < mid[1] + 0.0165) & (X[:, 1] > mid[1] - 0.033)))
    # the deep ones that stay move with the bone, not with the skin in front of them
    X = S.xyz(f)
    depth, dx = depth_of(X), np.abs(X[:, 0] - mid[0])
    skin = np.isin(f["seg_label"], (A.FACE, A.LIP_LOWER, A.LIP_UPPER)) & (f["anchored"] == 0) & (X[:, 2] > mid[2] - 0.12)
    above = X[:, 1] >= rig.seam_y(X[:, 0]) - 0.002
    by_eye = np.any([np.linalg.norm(X[:, :2] - rig.eye_contour(s).mean(0)[:2], axis=1) < 0.034 for s in A.SIDES], 0)
    with_head = skin & ((by_eye & (depth > 0.005) & (X[:, 1] > mid[1] + 0.03))
                        | ((depth > 0.006) & (dx < 0.045) & above & (X[:, 1] < mid[1] + 0.034)))
    with_jaw = skin & (depth > 0.006) & (dx < 0.032) & (X[:, 1] < rig.seam_y(X[:, 0]) - 0.002) & (X[:, 1] > mid[1] - 0.045)
    f["seg_label"][with_head] = A.HEAD_RIGID
    f["seg_label"][with_jaw] = A.MOUTH_LOWER
    f["seg_conf"][with_head | with_jaw] = 1
    f = _off_the_opening(f, rig, depth)
    log(f"  deep splats behind the openings: {n - S.count(f)} removed, {int((with_head | with_jaw).sum())} bound to head or jaw")
    return f


def _off_the_opening(f: dict, rig: FaceRig, depth: np.ndarray) -> dict:
    """Wide deep splats whose tails reach into the mouth's opening (a haze over it): squeezed until the opening lies
    three sigmas out, removed when they sit at its edge."""
    X, C, o = S.moments(f)
    (x0, x1), mid = rig.corners, rig.mouth_centre
    y, jaw = rig.seam_y(np.clip(X[:, 0], x0, x1)), f["seg_label"] == A.MOUTH_LOWER
    deep = (f["anchored"] == 0) & ~np.isin(f["seg_label"], (*A.EYE_LABEL.values(), A.LID)) & (depth > 0.003) & (X[:, 2] > mid[2] - 0.13)
    sx, sy = np.sqrt(C[:, 0, 0]), np.sqrt(C[:, 1, 1])
    gx = np.maximum(x0 + 0.001 - X[:, 0], X[:, 0] - x1 + 0.001)
    # the opening runs from the seam down; for splats that ride on the jaw, from the seam up
    gy = np.where(jaw, y - 0.002 - X[:, 1], np.where(X[:, 1] > mid[1] - 0.03, X[:, 1] - y - 0.001, mid[1] - 0.04 - X[:, 1]))
    reach, sideways = deep & (gx < 3 * sx) & (gy < 3 * sy), gx / sx > gy / sy
    gap = np.where(sideways, gx, gy)
    drop = reach & (gap < 0.0015)
    squeeze = reach & ~drop
    for axis, m in ((0, squeeze & sideways), (1, squeeze & ~sideways)):
        k = np.nonzero(m)[0]
        var = C[k, axis, axis]
        shrink = np.minimum(1, (gap[k] / 3) ** 2 / var)
        c = C[k][:, :, axis]
        C[k] -= ((1 - shrink) / var)[:, None, None] * np.einsum("ni,nj->nij", c, c)
    g = S.with_moments(f, X, C, o)
    for k in f:
        if k.startswith(("scale_", "rot_")) or k == "opacity":
            g[k] = np.where(squeeze, g[k], f[k])
    return S.take(g, ~drop)


def refit(f: dict, rig: FaceRig, d: FaceDir, iters: int = 6000) -> dict:
    """`f` (clear_openings) with opacity and colour from the delivered splat's renders; without the marker fields."""
    w = d.work / "refit"
    shutil.rmtree(w, ignore_errors=True)
    target = face_centre(rig.body) + [0, 0.02, 0]
    poses = [circular_orbit(target, 0.7, el, 1, az, 0.0)[0] for az, el in VIEWS]
    names = [f"h{i:03d}" for i in range(len(VIEWS))]
    write_dataset(w / "dataset", [LENS] * len(poses), poses, names,
                  render(d.splat, w / "render", LENS, poses, names, background=(0, 0, 0)))
    frozen, anchored, g = f["frozen"] > 0, f["anchored"] > 0, f
    for r in range(ROUNDS):
        S.write_ply(w / "dataset" / "init.ply", g)
        run_b2ctrain([w / "dataset", "--total-train-iters", iters // ROUNDS, "--export-every", iters // ROUNDS,
                      "--export-path", w, "--export-name", "trained.ply", "--sh-degree", 3, "--seed", r,
                      "--background-color", ".5,.5,.5", "--background-noise-strength", ".5", *FROZEN_GEOMETRY,
                      "--lr-opac", "0.012" if r < OPACITY_ROUNDS else "1e-9"], w / "train.log")
        t = S.load(w / "trained.ply")
        if S.count(t) != S.count(f) or not np.isfinite(t["x"]).all():
            raise RuntimeError(f"the face refit changed the splats ({S.count(f)} -> {S.count(t)}), log {w / 'train.log'}")
        g = {k: np.where(frozen, v, t[k]) if is_appearance(k) else v for k, v in f.items()}
        g["opacity"] = np.where(anchored, f["opacity"], g["opacity"])
    near = np.linalg.norm(S.xyz(f) - rig.landmarks[A.NOSE_TIP], axis=1) < REFIT_RADIUS
    out = {k: np.where(near, g[k], v) if is_appearance(k) else v.copy() for k, v in f.items()}
    _line_the_mouth(out, rig)
    _shade_lip_edges(out, rig)
    _calm_outliers(out)
    return {k: v for k, v in out.items() if k not in ("frozen", "anchored")}


def _line_the_mouth(f: dict, rig: FaceRig) -> None:
    """Delivered splats deep in the head that a line of sight through the open mouth can meet. The closed lips hid them,
    so no view ever corrected their colour (saturated reds were seen): the mouth's dark lining colour instead."""
    X, mid = S.xyz(f), rig.mouth_centre
    behind = rig.seam_z(X[:, 0]) - X[:, 2]
    depth = rig.skin_depth(X, rig.landmarks[A.NOSE_TIP], 0.12, 6, 1e-3, exclude=rig.eye_verts)
    k = np.nonzero((f["anchored"] == 0) & (f["seg_label"] != A.MOUTH_LOWER) & (depth > 0.010) & (behind > 0.010) & (behind < 0.12)
                   & (np.linalg.norm(X[:, :2] - mid[:2], axis=1) < 0.03 + 0.35 * behind))[0]
    S.set_rgb(f, np.tile(np.array(LINING_COLOUR) * 0.45, (len(k), 1)), k)
    for q in S.rest_keys(f):
        f[q][k] = 0


def _shade_lip_edges(f: dict, rig: FaceRig) -> None:
    """The splats within 2 mm of the seam saw the dark line between the closed lips: held between a darkened and a plain
    version of the lip's own colour, so the line does not stay on the lips when they part."""
    X, label = S.xyz(f), f["seg_label"]
    (x0, x1), h = rig.corners, np.abs(X[:, 1] - rig.seam_y(X[:, 0]))
    lip = np.isin(label, (A.LIP_LOWER, A.LIP_UPPER)) & (X[:, 0] > x0 - 0.001) & (X[:, 0] < x1 + 0.001)
    k = np.nonzero(lip & (h < 0.002))[0]
    col, lower, ref = S.rgb(f, k), label[k] == A.LIP_LOWER, np.zeros((len(k), 3))
    for q in (A.LIP_LOWER, A.LIP_UPPER):
        body = np.nonzero(lip & (label == q) & (h > 0.0024) & (h < 0.0045))[0]
        m = label[k] == q
        ref[m] = np.median(S.rgb(f, body)[cKDTree(X[body, :1]).query(X[k[m], :1], k=25)[1]], 1)
    t = np.clip(h[k] / 0.002, 0, 1)[:, None]
    col = np.clip(col, ref * np.where(lower[:, None], 0.60 + 0.32 * t, 0.28 + 0.6 * t), ref * (0.80 + 0.25 * t))
    P = np.c_[X[k], label[k].astype(float)]   # neighbours on the same lip
    col = np.where((h[k] < 0.0016)[:, None], np.median(col[cKDTree(P).query(P, k=14)[1]], 1), col)
    S.set_rgb(f, col, k)
    for q in S.rest_keys(f):
        f[q][k] *= h[k] > 0.0014


def _calm_outliers(f: dict) -> None:
    """Seeds that no view saw keep arbitrary colours: their neighbours' median, without view dependence."""
    X, rest = S.xyz(f), S.rest_keys(f)
    for label, limit in ((A.LIP_LOWER, 0.13), (A.LIP_UPPER, 0.13), (A.LID, 0.20)):
        k = np.nonzero((f["anchored"] > 0) & (f["frozen"] == 0) & (f["seg_label"] == label))[0]
        if len(k) < 50:
            continue
        col, sh = S.rgb(f, k), np.linalg.norm(np.stack([f[q][k] for q in rest], 1), axis=1)
        median = np.median(col[cKDTree(X[k]).query(X[k], k=40)[1]], 1)
        bad = (np.abs(col - median).max(1) > limit) | (sh > 4 * np.median(sh))
        S.set_rgb(f, median[bad], k[bad])
        for q in rest:
            f[q][k[bad]] = 0
