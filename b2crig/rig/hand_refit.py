"""Refit a subject's canonical finger slots to its splat, per hand, and keep a hand's refit only when it does no harm.

A capture's MHR hand (the SAM 3D Body single-image estimate; b2crunner's refit leaves the hands out) can sit beside the
fingers the splat has: palms-hana's index had 10 of ~2700 skin splats within 12 mm of its axis, its sibling capture
brawler-hana's 383. Every splat takes its skinning from the cage faces beside it, so a finger whose bones are somewhere
else shears across its neighbours when the fingers curl. `refit` moves the 54 finger model params (mhr.npz `hand_idx`),
nothing else, to minimise a two-way chamfer between the hand mesh and the opaque splats near it (each side clamped at
CLAMP so a stray splat cannot drag a finger), inside MHR's own limits and pulled gently towards the start.

`accept` is the gate: a hand keeps its refit only when its chamfer drops and no finger is harmed (its axis count,
AXIS_RADIUS, may fall, but not below 70% unless it keeps 100 splats); the other hand is judged alone.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree

from .contain import hand_vertices
from .mhr import MHRBody
from .skeleton import FINGERS

CLAMP = 0.015        # m
AXIS_RADIUS = 0.012  # m
FINGER_NAMES = ("index", "middle", "ring", "pinky", "thumb")
RIGHT_MAX_SLOT = 94   # hand_idx 68..94 are the right hand's (rig/skeleton.FINGER_ROT), 95..121 the left's


def axis_counts(J: np.ndarray, P: np.ndarray, side: str, radius: float = AXIS_RADIUS) -> list[int]:
    """Splats P within `radius` of each finger's knuckle-to-tip axis (index, middle, ring, pinky, thumb), each splat
    counted for its nearest finger."""
    ds = []
    for f in FINGER_NAMES:
        ids = FINGERS[f"{side}_{f}"]
        a, b = J[ids[0]], J[ids[-1]]
        L = np.linalg.norm(b - a)
        ax = (b - a) / L
        rel = P - a
        t = np.clip(rel @ ax, 0, L)
        ds.append(np.linalg.norm(rel - t[:, None] * ax, axis=1))
    ds = np.stack(ds, 1)
    k, dmin = ds.argmin(1), ds.min(1)
    return [int(((k == i) & (dmin < radius)).sum()) for i in range(len(FINGER_NAMES))]


def targets(body: MHRBody, P: np.ndarray, op: np.ndarray, glove: np.ndarray | None = None, radius: float = 0.04):
    """The opaque splats near each hand's mesh, per side: {"r": [n, 3], "l": ...}. `glove` (bool per splat) are kept for
    the chamfer (the glove's surface is where the hand is) but not for the axis counts."""
    V0 = body.verts_canon.astype(np.float64)
    hv = hand_vertices(body.npz_path)
    out = {}
    for s in "rl":
        near = (cKDTree(V0[hv[s]]).query(P)[0] < radius) & (op > 0.3)
        out[s] = near
    return out, hv


def refit(body: MHRBody, P: np.ndarray, op: np.ndarray, glove: np.ndarray | None = None, iters: int = 300,
          reg: float = 0.02, radius: float = 0.04) -> dict:
    """Optimise the finger slots. Returns {"model_params": [204] (refit), "verts", "joints", "rots" (world, posed at
    them), "report": {side: {"chamfer": (before, after), "counts": (before, after)}}}; the caller decides per hand
    with `accept`."""
    dev = body.device
    near, hv = targets(body, P, op, glove, radius)
    tg = {s: torch.as_tensor(P[near[s]], dtype=torch.float32, device=dev) for s in "rl"}
    hids = {s: torch.as_tensor(hv[s], device=dev) for s in "rl"}
    hi_idx = body.hand_idx.long()
    lo, hi = body.param_limits()
    lo, hi = lo[hi_idx], hi[hi_idx]
    p0 = body.model_params0[0, hi_idx].clone()
    d = torch.zeros_like(p0, requires_grad=True)

    def forward(delta):
        mp = body.model_params0.clone()
        mp[0, hi_idx] = torch.minimum(torch.maximum(p0 + delta, lo), hi)
        verts, skel = body.mhr(body.shape, mp, body.expr)
        return (verts[0] / 100) @ body._A.T + body._t, (skel[0, :, :3] / 100) @ body._A.T + body._t, mp

    def chamfer(Vp, s):
        D = torch.cdist(tg[s], Vp[hids[s]])
        return D.min(1).values.clamp(max=CLAMP).mean() + D.min(0).values.clamp(max=CLAMP).mean()

    def measure(delta):
        with torch.no_grad():
            Vp, Jp, _ = forward(delta)
            ch = {s: chamfer(Vp, s).item() for s in "rl"}
        Jn = Jp.cpu().numpy()
        gl = glove if glove is not None else np.zeros(len(P), bool)
        return ch, {s: axis_counts(Jn, P[near[s] & ~gl], s) for s in "rl"}

    ch0, ct0 = measure(d)
    opt = torch.optim.Adam([d], lr=0.02)
    for _ in range(iters):
        Vp, _, _ = forward(d)
        loss = chamfer(Vp, "r") + chamfer(Vp, "l") + reg * (d ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    ch1, ct1 = measure(d)
    with torch.no_grad():
        dd = d.detach().clone()
    return {"delta": dd, "hand_idx": hi_idx, "lo": lo, "hi": hi, "p0": p0,
            "report": {s: {"chamfer": (ch0[s], ch1[s]), "counts": (ct0[s], ct1[s])} for s in "rl"}}


def accept(rep: dict, healthy: int = 100, keep_share: float = 0.7) -> bool:
    """One hand's gate: its chamfer drops and no finger is harmed. A finger's axis count may fall (a neighbour that now
    sits on the right splats takes some of them), but not below `keep_share` of what it had unless it still has
    `healthy` splats."""
    (c0, c1), (n0, n1) = rep["chamfer"], rep["counts"]
    return c1 < c0 and all(b >= keep_share * a or b >= healthy for a, b in zip(n0, n1))


def apply(body: MHRBody, fit: dict, keep: dict) -> np.ndarray:
    """The model params [204] with the finger slots of the hands in `keep` ({"r": bool, "l": bool}) refit."""
    mp = body.model_params0[0].clone()
    idx = fit["hand_idx"]
    new = torch.minimum(torch.maximum(fit["p0"] + fit["delta"], fit["lo"]), fit["hi"])
    for s in "rl":
        if keep[s]:
            m = (idx <= RIGHT_MAX_SLOT) if s == "r" else (idx > RIGHT_MAX_SLOT)
            mp[idx[m]] = new[m]
    return mp.cpu().numpy().astype(np.float32)
