"""MediaPipe's side of the face rig. Needs only numpy, OpenCV and mediapipe (and pyrender for `register`).

b2crig's own environment need not have mediapipe, so the rest of the package calls this module in an interpreter that
does (`run`): $B2C_MEDIAPIPE_PYTHON, this interpreter, or ~/Projects/b2crunner/.venv.

    python -m b2crig.face.detect register DIR            DIR/{cameras.json,mesh.npz,*.png} -> DIR/detections.npz
    python -m b2crig.face.detect video SRC OUT.npz       SRC = a video file or a folder of PNG frames; --fps for frames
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("register"); p.add_argument("dir", type=Path)
    p = sub.add_parser("video"); p.add_argument("src", type=Path); p.add_argument("out", type=Path)
    p.add_argument("--fps", type=float, default=16.0)
    a = ap.parse_args()
    register(a.dir) if a.cmd == "register" else video(a.src, a.out, a.fps)
