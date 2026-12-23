"""The face rig's checks.

    sheet         the named test expressions, front and side
    rest_pose     the neutral face against the delivered splat, all around the head
    expressions   the budgeted face against the dense one on expressions it was not trained on, at three sizes
    readback      a synthetic talking clip: what the rig was asked against what MediaPipe sees, and against what the
                  tracker recovers from it
    follow        a driven clip: what MediaPipe reads off the actor against what it reads off the driven face
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..cameras import Intrinsics, circular_orbit
from . import anatomy as A
from . import detect
from .budget import RADIUS, head_centre, random_expressions
from .register import face_centre
from .rig import FaceRig
from .track import track
from .workspace import EXPRESSIONS, FaceDir, pose_expressions, psnr, render

FACE_PIXELS = (100, 200, 400)


def _lens(rig: FaceRig, pixels: int) -> Intrinsics:
    """A head-and-neck frame whose face is `pixels` tall."""
    height = np.linalg.norm(rig.landmarks[A.FOREHEAD] - rig.landmarks[A.CHIN])
    f, w, h = pixels * RADIUS / height, int(pixels * 1.4) // 4 * 4, int(pixels * 1.6) // 4 * 4
    return Intrinsics(w, h, f, f, w / 2, h / 2)


def _around(rig: FaceRig, azimuths):
    return [circular_orbit(head_centre(rig), RADIUS, 0, 1, float(a), 0.0)[0] for a in azimuths]


def _bgr(images) -> np.ndarray:
    return np.stack([im[..., :3] for im in images]).astype(float)


def sheet(rig: FaceRig, d: FaceDir, splat: Path, out: Path) -> None:
    expressions = {**EXPRESSIONS, "blink": dict.fromkeys(A.BLINK, d.blink)}
    names, views = list(expressions), ((0, 0), (40, -5))
    posed = rig.pose(pose_expressions(rig.body, list(expressions.values())))
    images = render(splat, d.work / "sheet", Intrinsics(480, 560, 1500.0, 1500.0, 240.0, 280.0),
                    [p for az, el in views for p in circular_orbit(face_centre(rig.body), 0.65, el, 1, az, 0.0) * len(names)],
                    [f"{n}_{v}" for v in range(len(views)) for n in names],
                    cage=(rig.layers(), np.concatenate([posed] * len(views))))
    tiles = [cv2.resize(im[..., :3], None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for im in images]
    for im, n in zip(tiles, names * len(views)):
        cv2.putText(im, n, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(out), np.vstack([np.hstack(tiles[i:i + len(names)]) for i in range(0, len(tiles), len(names))]))


def rest_pose(rig: FaceRig, d: FaceDir, splat: Path) -> dict:
    """dB against the delivered splat with a 400 px face."""
    az = np.arange(0, 360, 30)
    a, b = (_bgr(render(p, d.work / "eval" / f"rest_{n}", _lens(rig, 400), _around(rig, az), [f"a{x}" for x in az]))
            for n, p in (("face", splat), ("delivered", d.splat)))
    off = np.minimum(az, 360 - az)
    return {n: round(psnr(a[m], b[m]), 1) for n, m in
            (("front", off <= 30), ("sides", (off > 30) & (off < 150)), ("back", off >= 150))}


def expressions(rig: FaceRig, d: FaceDir, splat: Path, n: int = 8) -> dict:
    """dB in the mouth's and the eyes' boxes, frontal, on expressions no training view showed."""
    exprs, gaze = random_expressions(n, 77, d.blink)
    cage = rig.layers(), rig.pose(pose_expressions(rig.body, exprs), gaze=gaze)
    out = {}
    for px in FACE_PIXELS:
        K = _lens(rig, px)
        a, b = (_bgr(render(p, d.work / "eval" / f"expr{px}_{k}", K, _around(rig, [0] * n), [f"e{i}" for i in range(n)], cage=cage))
                for k, p in (("face", splat), ("dense", d.dense)))
        eyes = np.mean([rig.eye_contour(s).mean(0) for s in A.SIDES], 0)
        for name, P, (half, up, down) in (("mouth", rig.mouth_centre, (0.034, 0.018, 0.036)), ("eyes", eyes, (0.055, 0.014, 0.014))):
            q = K.fx / (RADIUS - (P[2] - head_centre(rig)[2]))
            x, y = K.cx + q * (P[0] - head_centre(rig)[0]), K.cy - q * (P[1] - head_centre(rig)[1])
            box = np.s_[:, int(y - up * q):int(y + down * q) + 1, int(x - half * q):int(x + half * q) + 1]
            out[f"{name}_{px}px"] = round(psnr(a[box], b[box]), 1)
    return out


# --- commanded against seen ---
VISEMES = {"rest": {}, "mm": {}, "aa": {A.JAW: 0.62}, "eh": {A.JAW: 0.38, **dict.fromkeys(A.SMILE, 0.25)},
           "ee": {A.JAW: 0.14, **dict.fromkeys(A.GRIN, 0.6)}, "oo": {A.JAW: 0.22, **dict.fromkeys(A.PUCKER, 0.75)},
           "oh": {A.JAW: 0.48, **dict.fromkeys(A.PUCKER, 0.45)}, "ss": {A.JAW: 0.07, **dict.fromkeys(A.GRIN, 0.4)}, "ll": {A.JAW: 0.28}}
SPEECH = "mm eh ll oh rest rest aa ss ee mm oo rest ss eh ll aa mm oh rest ee ll oo ss aa mm rest".split()


def talking_clip(blink: float, n: int = 270) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """9 s at 30 fps: speech, blinks, a smile, glances, a turning camera. -> expression, gaze, camera azimuths"""
    r, e, g = np.random.default_rng(3), np.zeros((n, A.N_EXPR)), np.zeros((n, 2))
    t = 12
    for v in SPEECH:
        length = int(r.integers(4, 8))
        for k, a in VISEMES[v].items():
            e[t:t + length, k] = a * r.uniform(0.8, 1.1)
        t += length
        if t >= 195:
            break
    e[205:255, list(A.SMILE)] = 0.75
    e = gaussian_filter1d(e, 1.7, axis=0)
    for b in (20, 76, 131, 190, 248):
        shut = np.array([0.32, 0.79, 1, 1, 0.74, 0.46, 0.23, 0.07]) * blink
        e[b:b + len(shut), list(A.BLINK)] = shut[:, None]
    g[60:110], g[110:150] = [16, 0], [-15, 0]
    return e, gaussian_filter1d(g, 1.2, axis=0), np.r_[np.zeros(60), 38 * np.sin(np.linspace(0, 2 * np.pi, n - 120)), np.zeros(60)]


def readback(rig: FaceRig, d: FaceDir, splat: Path) -> dict:
    e, gaze, az = talking_clip(d.blink)
    w = d.work / "eval" / "talk"
    K = Intrinsics(720, 880, 2250.0, 2250.0, 360.0, 440.0)
    render(splat, w, K,
           [circular_orbit(face_centre(rig.body), 0.65, 0, 1, float(a), 0.0)[0] for a in az], [f"{i:04d}" for i in range(len(e))],
           cage=(rig.layers(), rig.pose(pose_expressions(rig.body, e), gaze=gaze)))
    detect.run("video", w, w / "detections.npz", "--fps", 30)
    z = np.load(w / "detections.npz")
    s, ok = _Scores(z), z["ok"]
    shut = e[ok, A.BLINK[0]] > 0.9 * d.blink
    r = lambda a, b: round(float(np.corrcoef(a, b)[0, 1]), 2)
    tr = track(w / "detections.npz", rig, np.load(d.landmarks)["mesh"], K.fx)
    tracked = {"jaw_r": r(e[:, A.JAW], tr.expr[:, A.JAW]), "smile_r": r(e[:, A.SMILE[0]], tr.expr[:, A.SMILE[0]]),
               "pucker_r": r(e[:, A.PUCKER[0]], tr.expr[:, A.PUCKER[0]]), "blink_r": r(e[:, A.BLINK[0]], tr.blink.mean(1)),
               "gaze_side_r": r(gaze[:, 0], tr.gaze[:, 0])}
    return {"tracked": tracked, "frames_with_a_face": f"{ok.sum()}/{len(ok)}", "jaw_r": r(e[ok, A.JAW], s("jawOpen")),
            "smile_r": r(e[ok, A.SMILE[0]], s("mouthSmileLeft", "mouthSmileRight")),
            "pucker_r": r(e[ok, A.PUCKER[0]], s("mouthPucker")),
            "gaze_side_r": r(gaze[ok, 0], s("eyeLookOutLeft", "eyeLookInRight") - s("eyeLookInLeft", "eyeLookOutRight")),
            "blink_score_shut": round(float(s("eyeBlinkLeft", "eyeBlinkRight")[shut].mean()), 2)}


class _Scores:
    def __init__(self, z, keep=None):
        self.z, self.names, self.keep = z, [str(n) for n in z["names"]], z["ok"] if keep is None else keep

    def __call__(self, *names) -> np.ndarray:
        return self.z["blendshapes"][self.keep][:, [self.names.index(n) for n in names]].mean(1)


def follow(actor: Path, driven: Path) -> dict:
    """Correlations over the frames where a face is found in both detections."""
    a, b = np.load(actor), np.load(driven)
    ok = a["ok"] & b["ok"]
    if ok.sum() < 3:
        return {"frames": int(ok.sum())}

    def gap(z, i, j):
        L = z["landmarks"][ok]
        return np.linalg.norm(L[:, i] - L[:, j], axis=1) / np.linalg.norm(L[:, A.FOREHEAD] - L[:, A.CHIN], axis=1)

    sa, sb = _Scores(a, ok), _Scores(b, ok)
    pairs = {"lip_opening": (gap(a, 13, 14), gap(b, 13, 14)), "mouth_width": (gap(a, 61, 291), gap(b, 61, 291))}
    for n, k in (("blink", ("eyeBlinkLeft", "eyeBlinkRight")), ("gaze_side", ("eyeLookOutLeft", "eyeLookInRight")),
                 ("brow_up", ("browInnerUp", "browOuterUpLeft", "browOuterUpRight"))):
        pairs[n] = sa(*k), sb(*k)
    out = {"frames": int(ok.sum())}
    for n, (x, y) in pairs.items():
        moving = np.ptp(x) > (0.02 if n in ("lip_opening", "mouth_width") else 0.08)
        out[n] = round(float(np.corrcoef(x, y)[0, 1]), 2) if moving and y.std() > 0 else None   # None: the actor holds it still
    return out
