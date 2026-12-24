"""A video of a face -> MHR expression, blink, gaze and head pose per frame.

Gauss-Newton on MediaPipe's landmarks (detect.video): per frame a head pose and 72 expression values, and for the whole
clip one 3D offset per landmark, which takes up that the actor is not the subject. Blinks come from the detector's own
blendshape scores (landmarks barely see them), gaze from the irises. Frames without a face are interpolated.

Measured against known expressions (docs/face-rig.md): jaw, smile, blink and sideways gaze follow well, brows poorly, and
vertical gaze not at all: `drive` leaves it out."""
from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from . import anatomy as A
from . import geometry as G
from .rig import FaceRig
from .workspace import GL, pose_expressions

FACE_HEIGHT = 0.17                    # metres, for the first guess of the distance
SMOOTH_SECONDS = 0.03
ITERATIONS, POSE_ONLY, IDENTITY_FROM = 60, 12, 15
LIP_WEIGHT, INNER_LIP_WEIGHT, OUTLINE_WEIGHT = 6.0, 14.0, 0.25   # the face's outline landmarks slide over the skin
PRIOR, PRIOR_MAIN, PRIOR_WEIGHT = 0.25, 0.6, 3.0
MAX_EXPRESSION = 1.2                 # MHR's dimensions are activations: one-sided
SPARSE, SYMMETRIC = 0.1, 3.0         # pulls towards few activations, and towards equal ones left and right
MIRRORED = 0.8                       # correlation from which two dimensions are each other's mirror image
IDENTITY_SIGMA, IDENTITY_WEIGHT, LIP_IDENTITY = 0.006, 0.12, 6.0
RESIDUAL_SCALE = 0.008                # of the face's height
MIN_FRAMES = 8


@dataclass
class Track:
    expr: np.ndarray        # [T, 72], blink dimensions zero
    blink: np.ndarray       # [T, 2] closure 0..1 of the right and left eye
    gaze: np.ndarray        # [T, 2] yaw, pitch in degrees
    rotation: np.ndarray    # [T, 3, 3] head to camera (OpenCV axes)
    translation: np.ndarray  # [T, 3] of the head joint, metres
    found: np.ndarray       # [T] a face was detected
    size: np.ndarray        # width, height
    focal: float
    fps: float
    error: float            # median landmark residual, fraction of the face's height

    def save(self, path: Path) -> None:
        np.savez(path, **{f.name: getattr(self, f.name) for f in fields(self)})

    @classmethod
    def load(cls, path: Path) -> "Track":
        z = np.load(path)
        return cls(**{f.name: z[f.name] if z[f.name].ndim else float(z[f.name]) for f in fields(cls)})


def track(detections: Path, rig: FaceRig, mesh_landmarks: np.ndarray, focal: float | None = None) -> Track:
    """`mesh_landmarks`: landmarks.npz's `mesh`. `focal` in pixels (default 1.2 x the longer side: a phone's main lens)."""
    z = np.load(detections)
    found, size = z["ok"], z["wh"].astype(float)
    if found.sum() < MIN_FRAMES:
        raise RuntimeError(f"a face was found in only {found.sum()} of {len(found)} frames")
    seen, uv = np.nonzero(found)[0], z["landmarks"][found].astype(float)
    score = {str(n): z["blendshapes"][found, i] for i, n in enumerate(z["names"])}
    focal, fps = float(focal or 1.2 * size.max()), float(z["fps"])
    model = _LandmarkModel(rig, mesh_landmarks[:A.N_MESH_LANDMARKS])
    R, t, expr, error = _solve(model, uv, size / 2, focal)
    blink = np.stack([_closure(score["eyeBlinkRight"]), _closure(score["eyeBlinkLeft"])], 1)
    gaze = _gaze(rig, model.head, uv, R, t, size / 2, focal, blink)
    expr[:, list(A.BLINK)] = 0

    every = np.arange(len(found))
    fill = lambda x: np.stack([np.interp(every, seen, c) for c in x.reshape(len(x), -1).T], 1)
    smooth = lambda x: gaussian_filter1d(fill(x), SMOOTH_SECONDS * fps, axis=0)
    U, _, Vt = np.linalg.svd(smooth(R).reshape(-1, 3, 3))   # the nearest rotation to the smoothed matrix
    rot = (U * np.c_[np.ones((len(U), 2)), np.linalg.det(U @ Vt)][:, None]) @ Vt
    return Track(expr=smooth(expr), blink=fill(blink), gaze=smooth(gaze), rotation=rot, translation=smooth(t), found=found,
                 size=size, focal=focal, fps=fps, error=error)


class _LandmarkModel:
    """Where the 468 landmarks sit on MHR, relative to the head joint, and how each expression dimension moves them."""

    def __init__(self, rig: FaceRig, M: np.ndarray, step: float = 0.5):
        V = rig.body.verts_canon.astype(float)
        self.head = rig.body.joints_canon[rig.head_joint].astype(float)
        near_mouth = np.linalg.norm(V - M[A.LIP_TOP], axis=1) < 0.05
        # a lip's landmarks may only hold on to their own lip
        sets = {"upper": near_mouth & rig.upper, "lower": near_mouth & ~rig.upper,
                "any": np.linalg.norm(V - M[A.NOSE_TIP], axis=1) < 0.16}
        n = len(M)
        kind = np.full(n, "any", object)
        kind[A.LOWER_LIP], kind[A.UPPER_LIP] = "lower", "upper"
        idx, w = np.zeros((n, 4), int), np.zeros((n, 4))
        for name, m in sets.items():
            k, c = np.nonzero(kind == name)[0], np.nonzero(m)[0]
            d, i = cKDTree(V[c]).query(M[k], k=4)
            idx[k], w[k] = c[i], 1 / (d + 1e-4)
        w /= w.sum(1, keepdims=True)
        self.rest = M - self.head
        self.basis = np.zeros((n, 3, A.N_EXPR))
        for a in range(0, A.N_EXPR, 12):
            dims = range(a, min(a + 12, A.N_EXPR))
            moved = pose_expressions(rig.body, [{k: step} for k in dims]).verts.cpu().numpy() - V
            self.basis[:, :, a:a + len(dims)] = np.einsum("knvj,nv->njk", moved[:, idx], w) / step
        self.normals = G.vertex_normals(V, rig.faces)[idx[:, 0]]
        self.is_lip = np.isin(np.arange(n), A.UPPER_LIP + A.LOWER_LIP)
        self.weight = np.ones(n)
        self.weight[M[:, 2] < M[A.NOSE_TIP, 2] - 0.085] = OUTLINE_WEIGHT
        self.weight[self.is_lip] = LIP_WEIGHT
        self.weight[[i for p in A.LIP_PAIRS for i in p] + [78, 308]] = INNER_LIP_WEIGHT


def exp_so3(w: torch.Tensor) -> torch.Tensor:
    """[..., 3] rotation vectors -> [..., 3, 3]."""
    th = w.norm(dim=-1).clamp(min=1e-9)[..., None, None]
    K = skew(w) / th
    return torch.eye(3, dtype=w.dtype, device=w.device) + torch.sin(th) * K + (1 - torch.cos(th)) * K @ K


def skew(v: torch.Tensor) -> torch.Tensor:
    a, b, c = v.unbind(-1)
    o = torch.zeros_like(a)
    return torch.stack([o, -c, b, c, o, -a, -b, a, o], -1).reshape(*v.shape[:-1], 3, 3)


def _solve(m: _LandmarkModel, uv: np.ndarray, centre: np.ndarray, focal: float):
    """-> rotations [T, 3, 3], translations [T, 3], expressions [T, 72], median residual / face height"""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ten = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float64, device=dev)
    T, n = len(uv), len(m.rest)
    height = np.linalg.norm(uv[:, A.FOREHEAD] - uv[:, A.CHIN], axis=1).clip(20)
    Y, X, D, N, W, C, H = map(ten, (uv[:, :n], m.rest, m.basis, m.normals, m.weight, centre, height))
    eye3 = torch.eye(3, dtype=torch.float64, device=dev)
    z = focal * FACE_HEIGHT / height
    R = ten(GL).repeat(T, 1, 1)
    t = ten(np.c_[(uv[:, :n].mean(1) - centre) * (z / focal)[:, None], z]) - R[0] @ X.mean(0)
    e, identity = ten(np.zeros((T, A.N_EXPR))), torch.zeros_like(X)
    prior = np.full(A.N_EXPR, PRIOR)
    prior[[A.JAW, *A.SMILE, *A.GRIN, *A.PUCKER, *A.BROW, *A.BLINK]] = PRIOR_MAIN
    prior = PRIOR_WEIGHT / ten(prior) ** 2
    pairs = torch.as_tensor(_mirror_pairs(m.rest, m.basis), dtype=torch.long, device=dev).reshape(-1, 2).T
    stiff = ten(T * IDENTITY_WEIGHT / IDENTITY_SIGMA ** 2 * np.where(m.is_lip, LIP_IDENTITY, 1.0))

    def linearize():
        q = torch.einsum("tij,tnj->tni", R, X + identity + torch.einsum("njk,tk->tnj", D, e))
        P = q + t[:, None]
        iz = 1 / P[..., 2]
        r = focal * P[..., :2] * iz[..., None] + C - Y
        J = torch.zeros(T, n, 2, 3, dtype=torch.float64, device=dev)
        J[..., 0, 0] = J[..., 1, 1] = focal * iz
        J[..., :2, 2] = -focal * P[..., :2] * iz[..., None] ** 2
        facing = -(torch.einsum("tij,nj->tni", R, N) * P / P.norm(dim=-1, keepdim=True)).sum(-1)
        s = (RESIDUAL_SCALE * H)[:, None]
        w = W * (facing.clamp(0, 0.4) / 0.4 * 0.97 + 0.03) / (1 + (r.norm(dim=-1) / s) ** 2 / 6) / s ** 2
        return r, J, J @ R[:, None], q, w

    for it in range(ITERATIONS):
        with_expr = it >= POSE_ONLY
        r, J, JR, q, w = linearize()
        F = torch.cat([J @ -skew(q), J] + ([torch.einsum("tnab,nbk->tnak", JR, D)] if with_expr else []), -1)
        AtA, g = torch.einsum("tnai,tn,tnaj->tij", F, w, F), torch.einsum("tnai,tn,tna->ti", F, w, r)
        k = F.shape[-1]
        damping = AtA.diagonal(dim1=1, dim2=2).mean(-1) * (1e-7 if it > 5 else 1e-4)
        AtA += torch.eye(k, dtype=torch.float64, device=dev) * damping[:, None, None]
        if with_expr:
            AtA[:, range(6, k), range(6, k)] += prior
            g[:, 6:] += prior * e + SPARSE * prior.mean()
            i, j = pairs + 6
            pull = SYMMETRIC * prior[pairs[0]]
            apart = pull * (e[:, pairs[0]] - e[:, pairs[1]])
            AtA[:, i, i] += pull
            AtA[:, j, j] += pull
            AtA[:, i, j] -= pull
            AtA[:, j, i] -= pull
            g[:, i] += apart
            g[:, j] -= apart
            free = torch.full((T, 6), np.inf, dtype=e.dtype, device=dev)
            dx = _bounded_step(AtA, g, torch.cat([-free, -e], 1), torch.cat([free, MAX_EXPRESSION - e], 1))
        else:
            dx = -torch.linalg.solve(AtA, g)
        R, t = exp_so3(dx[:, :3]) @ R, t + dx[:, 3:6]
        if with_expr:
            e = (e + dx[:, 6:]).clamp(0.0, MAX_EXPRESSION)   # rounding only: the step keeps to the bounds
        if it >= IDENTITY_FROM and it % 3 == 0:
            r, _, JR, _, w = linearize()
            hess = torch.einsum("tnai,tn,tnaj->nij", JR, w, JR) + eye3 * stiff[:, None, None]
            identity = identity - torch.linalg.solve(hess, torch.einsum("tnai,tn,tna->ni", JR, w, r) + stiff[:, None] * identity)
            for a, b in A.LIP_PAIRS:   # both lips by the same amount: a shut mouth stays shut
                identity[[a, b]] = (identity[a] + identity[b]) / 2
    r = linearize()[0]
    return R.cpu().numpy(), t.cpu().numpy(), e.cpu().numpy(), float((r.norm(dim=-1) / H[:, None]).median())


def _bounded_step(H: torch.Tensor, g: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, passes: int = 12) -> torch.Tensor:
    """[T, k] x minimising x H x / 2 + g x within lo..hi, by a primal-dual active set. Solving first and clamping after
    lets values near a bound flip from one iteration to the next, and the clip's result then hangs on rounding."""
    at_lo, at_hi = torch.zeros_like(g, dtype=torch.bool), torch.zeros_like(g, dtype=torch.bool)
    scale = H.diagonal(dim1=1, dim2=2)
    eye = torch.eye(g.shape[1], dtype=g.dtype, device=g.device)
    for _ in range(passes):
        held = at_lo | at_hi
        value = torch.where(at_lo, lo, torch.where(at_hi, hi, torch.zeros_like(g)))
        rhs = torch.where(held, value, -g - (H @ value[..., None])[..., 0])
        both_free = (~held[:, :, None] & ~held[:, None, :]).to(H.dtype)
        x = torch.linalg.solve(H * both_free + eye * held[:, None, :], rhs)
        push = -((H @ x[..., None])[..., 0] + g) * held / scale      # what the bound holds back, as a step
        now_lo, now_hi = push + x < lo, push + x > hi
        now_lo |= at_lo & (push < 0)
        now_hi |= at_hi & (push > 0)
        if torch.equal(now_lo, at_lo) and torch.equal(now_hi, at_hi):
            break
        at_lo, at_hi = now_lo, now_hi
    return x.clamp(lo, hi)


def _mirror_pairs(rest: np.ndarray, basis: np.ndarray) -> list[tuple[int, int]]:
    """The expression dimensions that are each other's mirror image, by the landmarks' motion. One view of a turned head
    hardly tells them apart, and noise then makes a crooked mouth."""
    flip = np.array([-1.0, 1.0, 1.0])
    partner = cKDTree(rest).query(rest * flip)[1]
    unit = lambda B: B.reshape(-1, B.shape[2]) / np.linalg.norm(B.reshape(-1, B.shape[2]), axis=0).clip(1e-9)
    C = unit(basis).T @ unit(basis[partner] * flip[None, :, None])
    best, sure = C.argmax(1), C.max(1) > MIRRORED
    return [(i, int(j)) for i, j in enumerate(best) if sure[i] and i < j and best[j] == i]


def _closure(score: np.ndarray) -> np.ndarray:
    """A blink score as closure 0..1 of this actor's own range: people's open eyes score differently."""
    lo, hi = np.quantile(score, 0.3), max(0.55, np.quantile(score, 0.995))
    return np.clip((score - lo - 0.08) / max(hi - lo - 0.12, 0.05), 0, 1)


def _gaze(rig, head, uv, R, t, centre, focal, blink) -> np.ndarray:
    """[T, 2] degrees from the clip's median direction: each iris put back on its eyeball, the eye nearer the camera
    counting more, and nothing read off shut eyes."""
    names = [str(n) for n in rig.body.mhr.character_torch.skeleton.joint_names]
    yaw = np.degrees(np.arctan2(R[:, 0, 2], -R[:, 2, 2]))
    total, weight = np.zeros((len(uv), 2)), np.zeros((len(uv), 1))
    for s, sign in zip(A.SIDES, (1, -1)):
        eye = R @ (rig.body.joints_canon[names.index(f"{s}_eye")] - head) + t
        ray = np.c_[(uv[:, A.IRIS[s]] - centre) / focal, np.ones(len(uv))]
        q = np.einsum("tji,tj->ti", R, ray * (eye[:, 2:] - 0.011) - eye)
        w = np.clip(1 + sign * yaw / 40, 0.1, 2)[:, None]
        total += w * np.degrees(np.arcsin(np.clip(q[:, :2] / 0.0118, -0.7, 0.7)))
        weight += w
    g = total / weight
    g -= np.median(g, 0)
    shut, frames = blink.max(1) > 0.4, np.arange(len(g))
    if shut.all():
        return np.zeros_like(g)
    return np.stack([np.interp(frames, frames[~shut], c[~shut]) for c in g.T], 1)
