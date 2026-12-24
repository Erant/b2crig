"""The whole face rig, from a splat and its subject directory to FACE_DIR/face.ply (tools/face_rig.py, tools/rig_subject.py).

On a subject that also gets the pose containment fine-tune (tools/cage_train.py), this runs after it. The fine-tune's
views never show an open mouth, so it wears down what is in there: 39.9 -> 35.4 dB on unseen expressions, a hole where
the teeth were. The other way round nothing is lost: only the head is trained here, leak outside the posed silhouette
1.2 -> 1.3 px per view (47 without the fine-tune). Both in one training did worse on every count: 2.0 px, 37.2 dB, and the
body at rest 28 dB from the delivered splat instead of 36."""
from __future__ import annotations

import time

from . import blink, budget, evaluate, finish, mouth, refit, register, seeds, surgery
from . import splats as S
from .rig import FaceRig
from .workspace import FaceDir


def build(d: FaceDir, extra: float = 0.0, log=print) -> tuple[FaceRig, dict]:
    """Rigs the face of d.splat; writes everything FaceDir lists. -> the rig, a report"""
    seconds = {}

    def stage(name, fn, *args, **kw):
        t = time.time()
        log(f"face_rig: {name}")
        out = fn(*args, **kw)
        seconds[name] = round(time.time() - t, 1)
        return out

    body = d.body()
    landmarks = stage("register", register.register, d, body)
    rig = stage("rig", FaceRig.build, d, body)
    f = stage("surgery", surgery.separate, S.load(d.splat), rig)
    f, palette = stage("seeds", seeds.seed, f, rig, d)
    rig.save(d.rig)
    f = stage("mouth", mouth.add_mouth, f, rig, palette)
    f = stage("clear", refit.clear_openings, f, rig)
    anchored = f["anchored"] > 0
    dense = stage("refit", refit.refit, f, rig, d)
    S.write_ply(d.dense, dense)
    d.save_meta(blink=stage("blink", blink.closing_amplitude, dense, rig, d))
    face = stage("budget", budget.distill, dense, anchored, rig, d, extra=extra)
    S.write_ply(d.work / "face_unfinished.ply", face)
    face = stage("finish", finish.finish, face, rig, d)
    S.write_ply(d.face, face)
    stage("sheet", evaluate.sheet, rig, d, d.face, d.root / "sheet.png")
    report = {"splats": S.count(face), "delivered_splats": S.count(S.load(d.splat)), "landmarks": landmarks}
    d.save_meta(**report, seconds=seconds)
    return rig, report
