"""MediaPipe's side of the face rig. Needs only numpy, OpenCV and mediapipe (pyrender for `register`, SciPy for `follow`).

b2crig's own environment need not have mediapipe, so the rest of the package calls this module in an interpreter that
does (`run`): $B2C_MEDIAPIPE_PYTHON, this interpreter, or ~/Projects/b2crunner/.venv.

    python -m b2crig.face.detect register DIR            DIR/{cameras.json,mesh.npz,*.png} -> DIR/detections.npz
    python -m b2crig.face.detect video SRC OUT.npz       SRC = a video file or a folder of PNG frames; --fps for frames
    python -m b2crig.face.detect follow FRAMES FIT.npz OUT.npz --focal PX --fps FPS
                                                         a full-body video: a small face, found with the body fits' help
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

import numpy as np

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
N_LANDMARKS, N_BLENDSHAPES = 478, 52


def interpreter() -> str:
    if os.environ.get("B2C_MEDIAPIPE_PYTHON"):
        return os.environ["B2C_MEDIAPIPE_PYTHON"]
    if importlib.util.find_spec("mediapipe"):
        return sys.executable
    dev = Path.home() / "Projects" / "b2crunner" / ".venv" / "bin" / "python"
    if dev.exists():
        return str(dev)
    raise RuntimeError("no interpreter with mediapipe: install it, or set B2C_MEDIAPIPE_PYTHON")


def run(*args) -> None:
    """This module in the mediapipe interpreter; a failure raises with its output's tail."""
    root = str(Path(__file__).resolve().parents[2])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")]))}
    r = subprocess.run([interpreter(), "-m", "b2crig.face.detect", *map(str, args)], capture_output=True, text=True, env=env)
    if r.returncode:
        raise RuntimeError(f"face detection ({args[0]}) failed:\n{(r.stdout + r.stderr)[-1500:]}")


def model_path() -> Path:
    """The landmark model: $B2C_FACE_LANDMARKER, else downloaded once to ~/.cache/b2crig."""
    if os.environ.get("B2C_FACE_LANDMARKER"):
        return Path(os.environ["B2C_FACE_LANDMARKER"])
    p = Path.home() / ".cache" / "b2crig" / "face_landmarker.task"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        part = p.with_suffix(f".{os.getpid()}.part")
        urllib.request.urlretrieve(MODEL_URL, part)
        part.replace(p)
    return p


class Landmarker:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        self.mp = mp
        self.net = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(model_path())), num_faces=1, output_face_blendshapes=True,
            min_face_detection_confidence=0.3, min_face_presence_confidence=0.3))

    def __call__(self, rgb: np.ndarray):
        """-> landmarks [478, 2] in pixels and {blendshape: score}, or None"""
        r = self.net.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not r.face_landmarks:
            return None
        h, w = rgb.shape[:2]
        return (np.array([[p.x * w, p.y * h] for p in r.face_landmarks[0]]),
                {b.category_name: b.score for b in r.face_blendshapes[0]})


def _shaded_mesh(V: np.ndarray, F: np.ndarray, cam: dict, width: int, height: int) -> np.ndarray:
    """The body as a skin-coloured lit render: something the detector takes for a face."""
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import pyrender
    import trimesh
    at = np.eye(4)
    at[:3, :3], at[:3, 3] = cam["rotation"], cam["position"]
    fill = np.eye(4)
    fill[:3, 3] = [0.3, 0.5, 0.0]
    scene = pyrender.Scene(ambient_light=[0.35] * 3, bg_color=[0.5, 0.5, 0.5, 1.0])
    scene.add(pyrender.Mesh.from_trimesh(
        trimesh.Trimesh(V, F, process=False), smooth=True, material=pyrender.MetallicRoughnessMaterial(
            baseColorFactor=[0.87, 0.68, 0.58, 1.0], metallicFactor=0.0, roughnessFactor=0.7)))
    scene.add(pyrender.IntrinsicsCamera(cam["fx"], cam["fy"], cam["cx"], cam["cy"]), pose=at)
    scene.add(pyrender.DirectionalLight(intensity=3.0), pose=at)
    scene.add(pyrender.PointLight(intensity=2.0), pose=at @ fill)
    renderer = pyrender.OffscreenRenderer(width, height)
    try:
        return np.asarray(renderer.render(scene)[0][:, :, :3])
    finally:
        renderer.delete()


def register(d: Path) -> None:
    import cv2
    cams, mesh, find = json.loads((d / "cameras.json").read_text()), np.load(d / "mesh.npz"), Landmarker()
    out = {k: np.full((len(cams["cameras"]), N_LANDMARKS, 2), np.nan) for k in ("splat", "mesh")}
    for i, c in enumerate(cams["cameras"]):
        splat = cv2.imread(str(d / f"{c['name']}.png"), cv2.IMREAD_UNCHANGED)[:, :, 2::-1]
        for k, im in (("splat", splat), ("mesh", _shaded_mesh(mesh["V"], mesh["F"], c, cams["width"], cams["height"]))):
            r = find(im)
            if r is not None:
                out[k][i] = r[0]
    np.savez(d / "detections.npz", **out)


def _frames(src: Path, fps: float):
    """-> frames per second, iterator of BGR frames"""
    import cv2
    if src.is_dir():
        return fps, (cv2.imread(str(f))[:, :, :3] for f in sorted(src.glob("*.png")))
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {src}")
    return cap.get(cv2.CAP_PROP_FPS) or fps, iter(lambda: cap.read()[1], None)


def video(src: Path, out: Path, fps: float) -> None:
    fps, frames = _frames(src, fps)
    find, L, S, ok, names, wh = Landmarker(), [], [], [], None, None
    for im in frames:
        wh = im.shape[1], im.shape[0]
        r = find(im[:, :, ::-1])
        ok.append(r is not None)
        L.append(r[0] if r else np.zeros((N_LANDMARKS, 2)))
        S.append(list(r[1].values()) if r else [0.0] * N_BLENDSHAPES)
        names = names or (list(r[1]) if r else None)
    if names is None:
        raise SystemExit(f"no face found in any of the {len(ok)} frames of {src}")
    np.savez(out, landmarks=np.array(L, np.float32), blendshapes=np.array(S, np.float32), names=names, ok=np.array(ok),
             wh=wh, fps=fps)


# --- a face in a full-body video ---
FACE_SIZE = 0.19                    # metres, forehead to chin as landmarked
CROP = 640                          # pixels: what the detector is shown of the frame around the face
HEAD_JOINT = 113
NEAR, PLAUSIBLE = 0.38, (0.5, 1.6)  # of the expected face size: distance from where the body has the face, and its size


def _crop(find: Landmarker, image: np.ndarray, centre: np.ndarray, side: float):
    import cv2
    x0, y0 = centre - side / 2
    s = CROP / side
    r = find(cv2.warpAffine(image, np.array([[s, 0, -x0 * s], [0, s, -y0 * s]]), (CROP, CROP), flags=cv2.INTER_CUBIC,
                            borderMode=cv2.BORDER_REPLICATE))
    return r and (r[0] / s + [x0, y0], r[1])


def follow(frames: Path, fit: Path, out: Path, focal: float, fps: float) -> None:
    """The detector misses most faces a few hundred pixels high in a whole frame, and takes other things for one. So it
    searches a crop that follows the face forwards and backwards through the clip; then the body fits say where the
    face must be, which rejects the false ones and points at where to look again."""
    import cv2
    from scipy.optimize import least_squares
    files = sorted(Path(frames).glob("*.png"))
    f = np.load(fit)
    joints, rots = f["joints"][:, HEAD_JOINT].astype(float), f["global_rots"][:, HEAD_JOINT].astype(float)
    if len(files) != len(joints):
        raise SystemExit(f"{len(files)} frames but {len(joints)} body fits")
    image = lambda i: cv2.imread(str(files[i]))[:, :, 2::-1].copy()
    h, w = image(0).shape[:2]
    find, best = Landmarker(), [None] * len(files)
    expected = FACE_SIZE * focal / joints[:, 2]
    size = lambda L: np.linalg.norm(L[10] - L[152])
    fits = lambda L, i: PLAUSIBLE[0] < size(L) / expected[i] < PLAUSIBLE[1]
    middle = lambda L: L[:468].mean(0)
    whole = [None] * len(files)
    for backwards in (False, True):
        last = None
        for i in range(len(files))[::-1 if backwards else 1]:
            if backwards and best[i] is not None:
                last = middle(best[i][0]), size(best[i][0])
                continue
            im = image(i)
            if not backwards:
                whole[i] = find(im)
            around = [(middle(whole[i][0]), size(whole[i][0]))] if whole[i] and fits(whole[i][0], i) else []
            for (c, s), k in ((a, k) for a in around + ([last] if last else []) for k in (2.4, 3.4)):
                r = _crop(find, im, c, k * s)
                if r and fits(r[0], i) and 0.6 < size(r[0]) / s < 1.6:
                    best[i], last = r, (middle(r[0]), size(r[0]))
                    break
    ok = np.array([b is not None for b in best])
    if ok.sum() < 3:
        find.net.close()   # left to the interpreter's exit it buries the message under its own traceback
        raise SystemExit(f"no face found in {len(files)} frames")
    # the middle of the face is a fixed point of the head: where, by the frames that agree
    centres = np.array([middle(b[0]) if b else np.zeros(2) for b in best])
    def project(o):
        X = joints + rots @ o
        return X[:, :2] / X[:, 2:] * focal + [w / 2, h / 2]
    o = least_squares(lambda o: ((project(o) - centres) / expected[:, None])[ok].ravel(), np.zeros(3), loss="soft_l1", f_scale=0.05).x
    at = project(o)
    ok &= np.linalg.norm(at - centres, axis=1) / expected < NEAR
    for i in np.flatnonzero(~ok):
        im = image(i)
        for k in (1.8, 2.4, 3.2):
            r = _crop(find, im, at[i], k * expected[i])
            if r and fits(r[0], i) and np.linalg.norm(middle(r[0]) - at[i]) / expected[i] < 0.8 * NEAR:
                best[i], ok[i] = r, True
                break
    names = list(next(b for b in best if b)[1])
    np.savez(out, landmarks=np.array([b[0] if k else np.zeros((N_LANDMARKS, 2)) for b, k in zip(best, ok)], np.float32),
             blendshapes=np.array([[b[1][n] for n in names] if k else [0.0] * len(names) for b, k in zip(best, ok)], np.float32),
             names=names, ok=ok, wh=(w, h), fps=fps)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("register"); p.add_argument("dir", type=Path)
    p = sub.add_parser("video"); p.add_argument("src", type=Path); p.add_argument("out", type=Path)
    p.add_argument("--fps", type=float, default=16.0)
    p = sub.add_parser("follow")
    for name in ("frames", "fit", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--focal", type=float, required=True); p.add_argument("--fps", type=float, required=True)
    a = ap.parse_args()
    if a.cmd == "register":
        register(a.dir)
    elif a.cmd == "video":
        video(a.src, a.out, a.fps)
    else:
        follow(a.frames, a.fit, a.out, a.focal, a.fps)
