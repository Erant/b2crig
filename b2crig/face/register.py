"""The splat's face and MHR's face in 3D, as the same 478 MediaPipe landmarks: detected on renders of both from the same
cameras and triangulated, so the detector's own bias cancels in the difference."""
from __future__ import annotations

import json
import shutil

import numpy as np

from ..cameras import Intrinsics, circular_orbit
from . import detect
from .workspace import GL, FaceDir, render

VIEWS = [(az, el) for el in (-12, 0, 12) for az in (-30, -15, 0, 15, 30)]
LENS = Intrinsics(1024, 1024, 2600.0, 2600.0, 512.0, 512.0)
RADIUS = 0.8
EYEBALL_VERTS = (2767, 2751)   # MHR vertices beside the nose bridge: the face's centre before any registration
MIN_VIEWS = 4


def face_centre(body) -> np.ndarray:
    return body.verts_canon[list(EYEBALL_VERTS)].mean(0).astype(float)


def triangulate(P: np.ndarray, uv: np.ndarray, rounds: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """[V, 3, 4] projections and [V, N, 2] pixels -> [N, 3] points and their median reprojection error (px). DLT,
    reweighted by 1 / error."""
    w = np.ones(uv.shape[:2])
    for _ in range(rounds):
        A = np.stack([w[..., None] * (uv[..., k, None] * P[:, None, 2] - P[:, None, k]) for k in (0, 1)], 2)   # [V, N, 2, 4]
        x = np.linalg.svd(A.transpose(1, 0, 2, 3).reshape(uv.shape[1], -1, 4))[2][:, -1]
        x = x / x[:, 3:]
        q = np.einsum("vij,nj->vni", P, x)
        e = np.linalg.norm(q[..., :2] / q[..., 2:] - uv, axis=-1)
        w = 1 / np.maximum(e, 1.0)
    return x[:, :3], np.median(e, 0)


def projections(cameras: list[dict]) -> np.ndarray:
    out = []
    for c in cameras:
        Rw2c = (np.array(c["rotation"]) @ GL).T
        K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
        out.append(K @ np.c_[Rw2c, -Rw2c @ np.array(c["position"])])
    return np.stack(out)


def register(d: FaceDir, body) -> dict:
    """Writes landmarks.npz: splat / mesh [478, 3] and splat_err / mesh_err (px)."""
    w = d.work / "register"
    shutil.rmtree(w, ignore_errors=True)
    target = face_centre(body) + [0, 0.03, 0]
    render(d.splat, w, LENS, [circular_orbit(target, RADIUS, el, 1, az, 0.0)[0] for az, el in VIEWS],
           [f"v{i:02d}" for i in range(len(VIEWS))])
    np.savez(w / "mesh.npz", V=body.verts_canon, F=body.faces)
    detect.run("register", w)
    P = projections(json.loads((w / "cameras.json").read_text())["cameras"])
    out, report, det = {}, {}, np.load(w / "detections.npz")
    for k in ("splat", "mesh"):
        ok = ~np.isnan(det[k][:, 0, 0])
        if ok.sum() < MIN_VIEWS:
            raise RuntimeError(f"a face was found in {ok.sum()} of {len(ok)} renders of the {k}: is it facing +Z, with "
                               f"its face visible? (renders in {w})")
        out[k], out[f"{k}_err"] = triangulate(P[ok], det[k][ok])
        report[k] = {"views": int(ok.sum()), "median_px": round(float(np.median(out[f"{k}_err"])), 2)}
    np.savez(d.landmarks, **out)
    return report
