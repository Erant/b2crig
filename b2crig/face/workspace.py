"""A face rig's directory, and the few calls everything here makes into b2ctrain.

    FACE_DIR/
      face.json        subject directory, delivered splat, blink amplitude, counts, timings
      landmarks.npz    3D landmarks on the splat and on the MHR body
      rig.npz          the registered rig (rig.FaceRig)
      face.ply         the deliverable: the splat with a drivable face
      binding.alt      cage faces some of its splats follow instead of the nearest (rig/armpit.py): b2ctrain's
                       --alt-binding, `render(..., binding=)`. Needed as soon as the arms move
      dense.ply        the same before the splat budget: the teacher, not for use
      sheet.png        the test expressions, front and side
      drive/<name>/    a driven clip: track.npz, face.b2ccage, cameras.json, frames/
      work/            intermediate files; work/input holds the subject (mhr.npz, cages), the rest is safe to delete
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .. import b2ctrain as B
from ..cameras import Intrinsics, write_cameras
from ..rig.mhr import MHRBody, Posed
from . import anatomy as A

GREY = (0.5, 0.5, 0.5)
GL = np.diag([1.0, -1.0, -1.0])   # OpenGL camera axes <-> OpenCV's

# named test expressions: {expression dimension: amplitude}
EXPRESSIONS = {
    "neutral": {},
    "jaw25": {A.JAW: 0.25}, "jaw50": {A.JAW: 0.5}, "jaw100": {A.JAW: 1.0},
    "smile": dict.fromkeys(A.SMILE, 0.8), "grin": dict.fromkeys(A.GRIN, 0.8), "pucker": dict.fromkeys(A.PUCKER, 0.8),
    "ee": {A.JAW: 0.2, **dict.fromkeys(A.GRIN, 0.7)},
    "blink": dict.fromkeys(A.BLINK, 1.08)}


@dataclass
class FaceDir:
    root: Path

    def __post_init__(self):
        self.root = Path(self.root)
        self.meta = json.loads(self.meta_path.read_text()) if self.meta_path.exists() else {}

    @classmethod
    def create(cls, root: Path, subject: Path, splat: Path) -> "FaceDir":
        d = cls(root)
        d.work.mkdir(parents=True, exist_ok=True)
        d.meta = {"subject": str(Path(subject).resolve()), "splat": str(Path(splat).resolve())}
        d.save_meta()
        return d

    @classmethod
    def open(cls, root: Path) -> "FaceDir":
        d = cls(root)
        if not d.meta or not d.rig.exists():
            raise FileNotFoundError(f"{root} is not a rigged face: run tools/face_rig.py first")
        return d

    meta_path = property(lambda s: s.root / "face.json")
    landmarks = property(lambda s: s.root / "landmarks.npz")
    rig = property(lambda s: s.root / "rig.npz")
    face = property(lambda s: s.root / "face.ply")
    binding = property(lambda s: s.root / "binding.alt")
    dense = property(lambda s: s.root / "dense.ply")
    work = property(lambda s: s.root / "work")
    subject = property(lambda s: Path(s.meta["subject"]))
    splat = property(lambda s: Path(s.meta["splat"]))
    blink = property(lambda s: float(s.meta["blink"]))

    def save_meta(self, **values) -> None:
        self.meta.update(values)
        self.meta_path.write_text(json.dumps(self.meta, indent=1))

    def body(self, device: str = "cuda") -> MHRBody:
        return MHRBody(self.subject / "mhr.npz", device=device)


# --- expressions ---
def pose_expressions(body: MHRBody, expressions: Sequence[dict] | np.ndarray) -> Posed:
    """The canonical body under each expression: dicts {dimension: amplitude}, or an array [T, 72]; both are added to
    the subject's own fitted expression."""
    if isinstance(expressions, np.ndarray):
        add = expressions
    else:
        add = np.zeros((len(expressions), A.N_EXPR))
        for row, e in zip(add, expressions):
            for k, a in e.items():
                row[k] += a
    e = body.expr.repeat(len(add), 1) + torch.as_tensor(add, dtype=body.expr.dtype, device=body.expr.device)
    return body.pose(body.body0.expand(len(add), -1), expr=e)


# --- b2ctrain ---
def run_b2ctrain(args: Sequence, log: Path) -> None:
    """The binary with its output in `log`; a failure raises with the log's tail."""
    with open(log, "w") as f:
        code = subprocess.run([str(B.B2CTRAIN), *map(str, args)], stdout=f, stderr=subprocess.STDOUT).returncode
    if code:
        raise RuntimeError(f"b2ctrain {args[0]} failed ({code}), log {log}:\n{log.read_text()[-1500:]}")


def render(splat: Path, out: Path, K: Intrinsics, poses, names: Sequence[str], *, cage=None,
           binding: Path | None = None, background=GREY, per_view=None) -> list[np.ndarray]:
    """BGRA uint8 images of `splat` at the poses, rendered into `out`. `cage`: (layers, posed [len(names), V, 3]).
    `binding`: the splat's FaceDir.binding, for a cage whose arms move."""
    out.mkdir(parents=True, exist_ok=True)
    write_cameras(out / "cameras.json", K, poses, names, per_view=per_view)
    args = ["render", "--splat", splat, "--cameras", out / "cameras.json", "--output-dir", out,
            "--background", ",".join(f"{x:g}" for x in background)]
    if cage is not None:
        B.write_cage(out / "cage.b2ccage", cage[0], cage[1], names)
        args += ["--cage", out / "cage.b2ccage", "--cage-max-growth", f"{B.CAGE_MAX_GROWTH:g}"]
        if binding is not None:
            args += ["--alt-binding", binding]
    run_b2ctrain(args, out / "render.log")
    return [cv2.imread(str(out / f"{n}.png"), cv2.IMREAD_UNCHANGED) for n in names]


def straight_alpha(bgra: np.ndarray) -> np.ndarray:
    """A render on black as RGBA training target: colour divided by its alpha."""
    im = bgra.astype(np.float32)
    a = im[..., 3:] / 255
    col = np.where(a > 0, np.minimum(im[..., :3] / np.maximum(a, 1e-6), 255), 0)
    return (np.dstack([col, im[..., 3:]]) + 0.5).clip(0, 255).astype(np.uint8)


def write_dataset(ds: Path, K: Sequence[Intrinsics], poses, names: Sequence[str], images: Sequence[np.ndarray]) -> None:
    """A COLMAP text dataset of straight-alpha renders; `K` per view (one image size per lens)."""
    (ds / "images").mkdir(parents=True, exist_ok=True)
    lenses = sorted({(k.width, k.height, k.fx, k.fy, k.cx, k.cy) for k in K})
    lines = []
    for i, (k, (R, p), n, im) in enumerate(zip(K, poses, names, images)):
        cv2.imwrite(str(ds / "images" / f"{n}.png"), straight_alpha(im))
        Rw2c = (np.asarray(R) @ GL).T
        q, t = Rotation.from_matrix(Rw2c).as_quat(), -Rw2c @ p
        cam = lenses.index((k.width, k.height, k.fx, k.fy, k.cx, k.cy)) + 1
        lines.append(f"{i + 1} {q[3]} {q[0]} {q[1]} {q[2]} {t[0]} {t[1]} {t[2]} {cam} {n}.png\n\n")
    (ds / "cameras.txt").write_text("".join(
        f"{i + 1} PINHOLE {w} {h} {fx} {fy} {cx} {cy}\n" for i, (w, h, fx, fy, cx, cy) in enumerate(lenses)))
    (ds / "images.txt").write_text("".join(lines))
    (ds / "points3D.txt").write_text("")


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    return float(10 * np.log10(255 ** 2 / max(((a.astype(float) - b.astype(float)) ** 2).mean(), 1e-9)))
