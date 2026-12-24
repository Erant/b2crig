"""A rigged face posed by a track (track.Track), and rendered from the video's own camera."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from ..cameras import Intrinsics
from . import anatomy as A
from .rig import FaceRig
from .track import Track
from .workspace import GL, FaceDir, pose_expressions, render


def expression(tr: Track, rig: FaceRig, blink: float) -> np.ndarray:
    """[T, 72] MHR expression: the tracked one plus each eye's closure at this subject's own blink amplitude."""
    e = tr.expr.copy()
    e[:, _blink_dimensions(rig)] = tr.blink * blink
    return e


def _blink_dimensions(rig: FaceRig) -> list[int]:
    """The blink dimension of the right and of the left eye, by which side of the face each moves."""
    V = rig.body.verts_canon
    moved = np.linalg.norm(pose_expressions(rig.body, [{k: 0.5} for k in A.BLINK]).verts.cpu().numpy() - V, axis=2)
    x = (moved * V[:, 0]).sum(1) / moved.sum(1)
    right_first = np.argsort(x) if rig.eye_centre["r"][0] < rig.eye_centre["l"][0] else np.argsort(-x)
    return [A.BLINK[i] for i in right_first]


def pose(tr: Track, rig: FaceRig, blink: float) -> np.ndarray:
    """[T, V, 3] cage vertices (rig.layers()), the body in its canonical pose. Vertical gaze is not used: the iris
    landmarks do not carry it."""
    return rig.pose(pose_expressions(rig.body, expression(tr, rig, blink)), gaze=tr.gaze * [1, 0])


def cameras(tr: Track, rig: FaceRig, mesh_landmarks: np.ndarray):
    """The video's camera around the still head. -> Intrinsics, poses"""
    n = A.N_MESH_LANDMARKS
    head = rig.body.joints_canon[rig.head_joint] + (rig.landmarks[:n] - mesh_landmarks[:n]).mean(0)
    w, h = (int(x) for x in tr.size)
    return (Intrinsics(w, h, tr.focal, tr.focal, w / 2, h / 2),
            [(R.T @ GL, head - R.T @ t) for R, t in zip(tr.rotation, tr.translation)])


def drive(tr: Track, rig: FaceRig, d: FaceDir, out: Path, splat: Path | None = None) -> None:
    """Writes out/{track.npz, face.b2ccage, frames/NNNN.png}."""
    shutil.rmtree(out / "frames", ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    tr.save(out / "track.npz")
    K, poses = cameras(tr, rig, np.load(d.landmarks)["mesh"])
    names = [f"{i:04d}" for i in range(len(poses))]
    render(splat or d.face, out / "frames", K, poses, names, cage=(rig.layers(), pose(tr, rig, d.blink)),
           binding=None if splat else d.binding)
    for f in ("cage.b2ccage", "cameras.json"):
        (out / "frames" / f).replace(out / f.replace("cage.", "face."))
