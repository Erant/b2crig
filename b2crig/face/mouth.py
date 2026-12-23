"""Splats for the mouth's inside: ICT-FaceKit teeth, gums, tongue and socket, coloured from the subject's own lips and
eye whites, darker with depth. Never seen in the neutral pose, so none of it is refitted."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import anatomy as A
from . import geometry as G
from . import splats as S
from .rig import FaceRig
from .seeds import Palette, make

LIGHT = np.array([0, 0.25, 0.97])
THICKNESS = 0.08e-3
CLEAR_OF_SKIN = 0.0028   # metres behind the front skin, at least


@dataclass
class Look:
    part: str
    label: int
    spacing: float
    colour: np.ndarray
    max_depth: float          # metres behind the lips; deeper is never seen
    ambient: float
    diffuse: float
    dark_from: float          # occlusion: exp(-(depth - dark_from) / dark_over)
    dark_over: float


def _looks(p: Palette) -> list[Look]:
    tooth = np.clip(p.sclera * 1.42 * [1.0, 0.98, 0.92], 0, 0.92)
    gum = p.lip * [0.95, 0.85, 0.85]
    return [Look("teeth_upper", A.MOUTH_UPPER, 0.45e-3, tooth, 0.032, 0.35, 0.65, 0.008, 0.022),
            Look("teeth_lower", A.MOUTH_LOWER, 0.45e-3, tooth * 0.92, 0.032, 0.35, 0.65, 0.009, 0.020),
            Look("gum_upper", A.MOUTH_UPPER, 0.8e-3, gum * [0.85, 0.7, 0.7], 0.05, 0.55, 0.35, 0.005, 0.013),
            Look("gum_lower", A.MOUTH_LOWER, 0.8e-3, gum, 0.05, 0.45, 0.5, 0.006, 0.022),
            Look("socket", A.SOCKET, 1.2e-3, p.lip * [0.62, 0.32, 0.30], 0.095, 0.6, 0.4, 0.003, 0.011)]


def add_mouth(f: dict, rig: FaceRig, palette: Palette, log=print) -> dict:
    parts = [_part(f, rig, k) for k in _looks(palette)]
    log(f"  mouth interior: {sum(map(S.count, parts))} splats")
    return S.concat([f, *parts])


def _part(like: dict, rig: FaceRig, k: Look) -> dict:
    V, F = rig.parts[k.part].verts, rig.parts[k.part].faces
    n, centres = G.normalized(G.face_cross(V, F)), V[F].mean(1)
    where = rig.seam_z(centres[:, 0]) - centres[:, 2] < k.max_depth
    if k.part.startswith("teeth"):
        where &= n[:, 2] > -0.15   # their backs are never seen
    P, fi, _ = G.sample_surface(V, F, np.where(where, G.face_areas(V, F), 0), k.spacing)
    behind = rig.skin_depth(P, rig.mouth_centre, 0.07, 5, 5e-4) > CLEAR_OF_SKIN
    P, fi = P[behind], fi[behind]
    w = 1 / (np.linalg.norm(P[:, None] - V[F[fi]], axis=2) + 1e-5)
    smooth = G.normalized(np.einsum("nk,nkj->nj", w / w.sum(1, keepdims=True), G.vertex_normals(V, F)[F[fi]]), 1e-9)
    depth = rig.seam_z(P[:, 0]) - P[:, 2]
    shade = (k.ambient + k.diffuse * np.clip(smooth @ LIGHT, 0, 1)) * np.exp(-np.maximum(depth - k.dark_from, 0) / k.dark_over)
    across = G.normalized(np.cross(n[fi], [0.1, 1.0, 0.05]), 1e-9)
    f = make(like, P, np.stack([across, np.cross(n[fi], across), n[fi]], 2), 0.75 * k.spacing, THICKNESS,
             np.clip(k.colour[None] * shade[:, None], 0, 1), 0.98, k.label)
    f["frozen"][:] = 1
    return f
