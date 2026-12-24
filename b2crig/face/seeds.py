"""Small opaque splats anchored on the rig's surfaces, in place of the delivered ones, where the face opens and folds:
lips, eyelids, eyeballs, and an opaque layer under the skin around them so that no gap shows when it stretches.

They are sampled where the surface is largest over the test expressions and coloured from a frontal render. Two extra
fields mark splats: `anchored` (made here; its opacity is not refitted) and `frozen` (its colour is not either: hidden in
the neutral pose, so the photometric refit never sees it)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from ..cameras import Intrinsics, circular_orbit
from . import anatomy as A
from . import geometry as G
from . import splats as S
from .register import face_centre
from .rig import FaceRig
from .surgery import is_face
from .workspace import EXPRESSIONS, FaceDir, pose_expressions, render

EXTRA = ("frozen", "anchored")
SPACING, LID_SPACING, EYE_SPACING = 0.5e-3, 0.4e-3, 0.24e-3
OVERLAP = 0.78                # a splat's sigma in spacings
THICKNESS = 0.12e-3
HIDDEN_OPACITY = 3.0          # logit
POSES = ("jaw50", "jaw100", "grin", "blink", "ee")
LINING_COLOUR = (0.36, 0.13, 0.12)
UNDER_TOP = 0.026          # the opaque layer under the skin ends this far above the mouth
LAYERS = 8                 # its splats that overlap at a point
SURFACE_LABEL = {"face": A.LID, "lip_lower": A.LIP_LOWER, "lip_upper": A.LIP_UPPER}
IRIS_RADIUS = (5.2, 6.4)      # mm


@dataclass
class Palette:
    lip: np.ndarray           # colours the mouth interior is derived from
    sclera: np.ndarray


def make(like: dict, P, R, sigma_t, sigma_n, colour, opacity, label: int) -> dict:
    """Anchored splats with `like`'s fields: orientation columns (tangent, tangent, normal), no view dependence.
    `opacity` in 0..1."""
    n = len(P)
    f = {k: np.zeros(n, v.dtype) for k, v in like.items()}
    S.set_xyz(f, P)
    quat = Rotation.from_matrix(R).as_quat()[:, [3, 0, 1, 2]]
    for i in range(4):
        f[f"rot_{i}"] = quat[:, i].astype(np.float32)
    for i, s in enumerate((sigma_t, sigma_t, sigma_n)):
        f[f"scale_{i}"] = np.full(n, np.log(s), np.float32)
    S.set_rgb(f, colour)
    f["opacity"] = S.logit(np.broadcast_to(opacity, (n,))).astype(np.float32)
    f["seg_label"][:], f["seg_conf"][:] = label, 1
    f["frozen"], f["anchored"] = np.zeros(n, np.float32), np.ones(n, np.float32)
    return f


class FrontView:
    """The delivered face from the front: colours by projection."""
    LENS = Intrinsics(1400, 1600, 5000.0, 5000.0, 700.0, 800.0)

    def __init__(self, d: FaceDir, body):
        self.R, self.p = circular_orbit(face_centre(body) + [0, 0.02, 0], 0.8, 0, 1, 0, 0.0)[0]
        bgra = render(d.splat, d.work / "front", self.LENS, [(self.R, self.p)], ["front"])[0]
        self.image = bgra[:, :, 2::-1].astype(float) / 255

    def project(self, P: np.ndarray) -> np.ndarray:
        K, q = self.LENS, (P - self.p) @ np.asarray(self.R)
        return np.stack([K.cx + K.fx * q[:, 0] / -q[:, 2], K.cy - K.fy * q[:, 1] / -q[:, 2]], 1)

    def __call__(self, P: np.ndarray) -> np.ndarray:
        u = np.rint(self.project(P)).astype(int)
        return self.image[np.clip(u[:, 1], 0, self.LENS.height - 1), np.clip(u[:, 0], 0, self.LENS.width - 1)]


class _Surface:
    """One skin layer of the rig with the largest area each of its triangles takes over POSES."""

    def __init__(self, rig: FaceRig, posed: np.ndarray, name: str):
        L = next(L for L in rig.own if L.name == name)
        self.name, self.V, self.F, self.source = name, L.verts, L.faces, L.source
        self.posed = posed[:, rig.layer_slices()[name]].astype(float)
        self.area = np.maximum(G.face_areas(self.V, self.F), G.face_areas(self.posed, self.F).max(0))
        self.centres = self.V[self.F].mean(1)
        self.facing = G.vertex_normals(self.V, self.F)[self.F].mean(1)[:, 2]

    def sample(self, where: np.ndarray, spacing: float):
        P, fi, bary = G.sample_surface(self.V, self.F, np.where(where, self.area, 0), spacing)
        return P, G.face_frames(self.V, self.F, fi), fi, bary


def seed(f: dict, rig: FaceRig, d: FaceDir, log=print) -> tuple[dict, Palette]:
    """`f` (surgery.separate) with its lips, lids and eyeballs replaced. Also sets the rig's eyeball radii."""
    look = FrontView(d, rig.body)
    posed = rig.pose(pose_expressions(rig.body, [EXPRESSIONS[e] for e in POSES]))
    surfaces = {n: _Surface(rig, posed, n) for n in ("face", "lip_lower", "lip_upper")}
    lips = [_lip(f, rig, look, surfaces[n], n == "lip_upper") for n in ("lip_lower", "lip_upper")]
    lids = _lids(f, rig, look, surfaces["face"])
    eyes, sclera = [], []
    for s in A.SIDES:
        eye, white = _eyeball(f, rig, look, s)
        eyes.append(eye)
        sclera.append(white)
    under = [_layer_below(f, rig, look, surfaces[n], lining=False) for n in ("face", "lip_lower", "lip_upper")]
    lining = [_layer_below(f, rig, look, surfaces[n], lining=True) for n in ("lip_lower", "lip_upper", "face")]
    lids = S.take(lids, ~_over_open_eye(rig, S.xyz(lids)))
    kept = _without_replaced(f, rig)
    new = [*lining[::-1], *under[::-1], *lips, lids, *eyes]
    log(f"  seeds: {sum(map(S.count, new))} in, {S.count(f) - S.count(kept)} delivered splats out")
    line = rig.seam[3:8]
    lip = np.median(look(np.c_[line[:, :2] - [0, 0.006], line[:, 2]]), 0)
    return S.concat([kept, *new]), Palette(lip, np.mean(sclera, 0))


def _lip(like, rig, look, surf: _Surface, upper: bool) -> dict:
    P, R, _, _ = surf.sample(rig.mouth_ellipse(surf.centres) < 1, SPACING)
    f = make(like, P, R, OVERLAP * SPACING, THICKNESS, look(P),
             0.12 + 0.81 * np.clip((1 - rig.mouth_ellipse(P)) / 0.22, 0, 1), SURFACE_LABEL[surf.name])
    # the wet inside of the lip, hidden while the mouth is shut: the colour just outside it, darker
    (x0, x1), y = rig.corners, rig.seam_y(P[:, 0])
    k = ((rig.seam_z(P[:, 0]) - P[:, 2] > 0.0012) & (np.abs(P[:, 1] - y) < 0.0025)
         & (P[:, 0] > x0 + 0.0005) & (P[:, 0] < x1 - 0.0005))
    q = P[k].copy()
    q[:, 1] = y[k] + (0.0032 if upper else -0.0032)
    _hide(f, k, look(q) * 0.78)
    return f


def _hide(f: dict, k: np.ndarray, colour: np.ndarray) -> None:
    S.set_rgb(f, colour, k)
    f["frozen"][k], f["opacity"][k] = 1, HIDDEN_OPACITY


def _near_eye(rig, P) -> np.ndarray:
    return np.minimum(*(rig.eye_distance(P, s) for s in A.SIDES))


LID_REACH, LID_REACH_MOVING, LID_MOVES = 0.0075, 0.0140, 0.0010   # metres from the eye's contour; travel in a blink


def _lids(like, rig, look, surf: _Surface) -> dict:
    moves = rig.blink_travel[surf.source][surf.F].max(1) > LID_MOVES
    near = _near_eye(rig, surf.centres)
    where = (((near < LID_REACH) | ((near < LID_REACH_MOVING) & moves))
             & (np.abs(surf.centres[:, 2] - rig.landmarks[A.LID_TOP_R, 2]) < 0.03))
    P, R, fi, bary = surf.sample(where, LID_SPACING)
    edge = np.where(moves[fi], LID_REACH_MOVING, LID_REACH) - _near_eye(rig, P)
    f = make(like, P, R, OVERLAP * LID_SPACING, THICKNESS, look(P), 0.12 + 0.81 * np.clip(edge / 0.0025, 0, 1), A.LID)
    closed = np.einsum("nk,nkj->nj", bary, surf.posed[POSES.index("blink")][surf.F[fi]])
    for s in A.SIDES:
        _folded_lid(f, rig, look, P, closed, s)
    return f


def _folded_lid(f, rig, look, P, closed, side) -> None:
    """The upper lid's skin that only shows when the eye shuts: coloured like the lid above the crease."""
    c = rig.eye_contour(side)
    a, b = c[np.argmin(c[:, 0])], c[np.argmax(c[:, 0])]
    middle = lambda x: np.interp(x, [a[0], b[0]], [a[1], b[1]])
    k = np.nonzero((P[:, 0] > a[0] - 0.002) & (P[:, 0] < b[0] + 0.002) & (P[:, 1] > middle(P[:, 0]))
                   & (np.linalg.norm(closed - P, axis=1) > 0.0006))[0]
    if len(k) == 0:
        return
    # the closed lid's lower margin, per 1.5 mm of width
    column = np.floor((closed[k, 0] - a[0]) / 0.0015).astype(int)
    margin = np.full(max(column.max(), 0) + 1, np.nan)
    for i in range(len(margin)):
        if (column == i).sum() > 3:
            margin[i] = np.quantile(closed[k][column == i, 1], 0.02)
    known = ~np.isnan(margin)
    if not known.any():
        return
    margin = np.interp(np.arange(len(margin)), np.nonzero(known)[0], margin[known])
    k = k[(closed[k, 1] - margin[np.maximum(column, 0)] > 0.0011) & (rig.eye_distance(P[k], side) < 0.0028)]
    top = c[c[:, 1] > middle(c[:, 0])]
    top = top[np.argsort(top[:, 0])]
    y = np.interp(P[k, 0], top[:, 0], top[:, 1])
    above = [look(np.c_[P[k, 0], y + dy, P[k, 2]]) for dy in (0.0035, 0.0045, 0.0055, 0.0065)]
    _hide(f, k, np.median(above, 0))


def fit_eyeball(rig: FaceRig, side: str) -> float:
    """The largest radius whose sphere stays behind the closed lid."""
    c, V = rig.eye_centre[side], rig.verts
    lid = np.nonzero((rig.blink_travel > 0.002) & (np.linalg.norm(V - rig.eye_contour(side).mean(0), axis=1) < 0.02))[0]
    shut = pose_expressions(rig.body, [dict.fromkeys(A.BLINK, 0.95)]).verts.cpu().numpy()[0].astype(float)[lid] + rig.offset[lid]
    if len(shut) == 0:
        raise RuntimeError(f"no MHR eyelid near the splat's {side} eye: the face registration is off")
    over = rig.eye_distance(shut, side) < 0.002
    return float(np.linalg.norm((shut[over] if over.any() else shut) - c, axis=1).min() - 0.0013)


def _eyeball(like, rig, look, side) -> tuple[dict, np.ndarray]:
    """A sphere cap that carries the visible eye, continued under the lids by a plain sclera and a round iris, so the
    eye can turn. -> splats, sclera colour"""
    centre, r = rig.eye_centre[side], fit_eyeball(rig, side)
    rig.set_eye_radius(side, r)
    V, F = G.front_cap(centre, r, 64)
    fc = V[F].mean(1)
    shown = (fc[:, 2] > centre[2] + 0.25 * r) & (rig.eye_distance(fc, side) < 0.006)
    P, _, _ = G.sample_surface(V, F, G.face_areas(V, F) * shown, EYE_SPACING)
    n = G.normalized(P - centre)
    P = centre + n * r
    # the visible eye in the image: its white is the brightest part, its iris the dark blob
    mask = np.zeros(look.image.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.rint(look.project(rig.eye_contour(side))).astype(np.int32)], 1)
    ys, xs = np.nonzero(cv2.erode(mask, np.ones((7, 7))))
    px = look.image[ys, xs]
    lum = px.mean(1)
    sclera = np.median(px[lum > np.quantile(lum, 0.85)], 0)
    lo, hi = np.quantile(lum, 0.05), np.quantile(lum, 0.9)
    dark = lum < lo + 0.35 * (hi - lo)
    width = np.bincount(ys[dark] - ys.min())
    mm_per_px = 1 / np.linalg.norm(look.project(centre[None] + [[0.001, 0, r]])[0] - look.project(centre[None] + [[0, 0, r]])[0])
    iris_r = float(np.clip(width.max() * mm_per_px / 2, *IRIS_RADIUS))
    iris_x, iris_y = np.median(xs[dark]), np.nonzero(width > 0.85 * width.max())[0].mean() + ys.min()
    iris = np.median(px[dark], 0)
    uv = look.project(P)
    off = np.hypot(uv[:, 0] - iris_x, uv[:, 1] - iris_y) * mm_per_px
    white = np.clip((off - iris_r) / 0.5 + 0.5, 0, 1)[:, None]
    hidden = iris * (1 - white) + sclera * 0.85 * white
    seen = np.clip(-rig.eye_distance(P, side) / 0.0005, 0, 1)[:, None]
    across = np.cross(n, [0, 1.0, 0])
    across /= np.linalg.norm(across, axis=1, keepdims=True)
    f = make(like, P, np.stack([across, np.cross(n, across), n], 2), 0.72 * EYE_SPACING, THICKNESS,
             look(P) * seen + hidden * (1 - seen), 0.97, A.EYE_LABEL[side])
    f["frozen"][:] = 1
    return f, sclera


def _layer_below(like, rig, look, surf: _Surface, lining: bool) -> dict:
    """Under the skin around the reseeded lips: an opaque skin-coloured layer (nothing dark shows through when the cheek
    stretches), or deeper, facing the mouth, the dark lining of lips and cheeks."""
    c, mid = surf.centres, rig.mouth_centre
    if lining:
        where = ((rig.mouth_ellipse(c, 1.6) < 1) & (np.abs(c[:, 1] - rig.seam_y(c[:, 0])) > 0.0035) & (c[:, 1] < mid[1] + 0.017)
                 & (c[:, 1] > mid[1] - 0.034) & (c[:, 2] > mid[2] - 0.040) & (surf.facing > 0.35))
        spacing, depth, sigma, thick, opacity = 1.1e-3, 0.0026, 1.0e-3, 0.25e-3, 0.98
    else:
        where = ((rig.mouth_ellipse(c) > 0.88) & (rig.mouth_ellipse(c, 1.9) < 1) & (c[:, 1] < mid[1] + UNDER_TOP)
                 & (c[:, 2] > mid[2] - 0.045) & (surf.facing > 0.25))
        spacing, depth, sigma, thick, opacity = 0.9e-3, 0.0016, 0.8e-3, 0.2e-3, 0.97
    P, R, _, _ = surf.sample(where, spacing)
    outward = R[:, :, 2] * np.sign(R[:, 2, 2])[:, None]
    colour = np.tile(LINING_COLOUR, (len(P), 1)) if lining else look(P)
    if not lining:     # what LAYERS overlapping splats cover together falls smoothly to nothing: an edge would show as a line
        cover = np.minimum(np.clip((1 - rig.mouth_ellipse(P, 1.9)) / 0.29, 0, 1), np.clip((mid[1] + UNDER_TOP - P[:, 1]) / 0.012, 0, 1))
        cover = cover * cover * (3 - 2 * cover)
        opacity = np.maximum(1 - (1 - 0.995 * cover) ** (1 / LAYERS), 0.002) * np.where(cover > 0.999, opacity / (1 - 0.005 ** (1 / LAYERS)), 1)
    f = make(like, P - outward * depth, R, sigma, thick, colour, opacity, SURFACE_LABEL[surf.name])
    f["frozen"][:] = float(lining)
    return f


def _over_open_eye(rig, P) -> np.ndarray:
    """Lid seeds that would lie on the open eyeball."""
    out = np.zeros(len(P), bool)
    for s in A.SIDES:
        out |= (rig.eye_distance(P, s) < -0.0002) & (np.linalg.norm(P - rig.eye_centre[s], axis=1) > rig.eye_radius[s] - 0.0006)
    return out


def _without_replaced(f: dict, rig: FaceRig) -> dict:
    """The delivered splats the seeds do not replace, unmarked."""
    X = S.xyz(f)
    face = is_face(f) & (X[:, 2] > rig.mouth_centre[2] - 0.11)
    moves = rig.blink_travel[cKDTree(rig.verts).query(X)[1]] > LID_MOVES
    drop = (face & (rig.mouth_ellipse(X) < 0.80)) | np.isin(f["seg_label"], list(A.EYE_LABEL.values()))
    for s in A.SIDES:
        q = rig.eye_distance(X, s)
        drop |= face & ((q < 0.0052) | ((q < 0.0117) & moves))
    zeros = np.zeros(S.count(f), np.float32)
    return S.take({**f, "frozen": zeros, "anchored": zeros}, ~drop)
