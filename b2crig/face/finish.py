"""The rigged splat made fit for a moving body: loose splats, colours no view settled, hair, and the armpits.

The face refit works on the head in its rest pose. A driven body swings the hair, lifts the arms and turns the head, and
shows what the capture's pose hid. This runs last, over the whole splat; the modules it calls are rig/recolour,
rig/hair and rig/armpit.
"""
from __future__ import annotations

import json

import numpy as np

from ..rig import armpit, hair, recolour
from ..rig.binding import write_alt
from . import splats as S
from .rig import FaceRig
from .workspace import FaceDir

HAIR_LABEL, MIN_HAIR = 4, 300
LONG_HAIR = {"smooth": 15, "k_tip": 0.012, "k_root": 0.25, "collide_margin": 0.025, "extra": {}}   # hair.HairParams


def finish(f: dict, rig: FaceRig, d: FaceDir, log=print) -> dict:
    """-> the splat to deliver. Writes d.binding, and the hair shell into the subject's cages."""
    f = recolour.by_tag(recolour.crumbs(f, rig.body.verts_canon, log), log)
    f = _hair_shell(f, rig, d, log)
    sides = armpit.sides(f, rig.body, rig.layers(), rig.base, log)
    f, kept = recolour.behind_arms(f, sides.arm, sides.loose, log)
    face = sides.take(kept).face
    moved = np.flatnonzero(face >= 0)
    write_alt(d.binding, moved, face[moved], 1.0)
    return f


def _hair_shell(f: dict, rig: FaceRig, d: FaceDir, log) -> dict:
    """Hair and what is worn in it on one shell that hangs from the head, instead of a layer that copies the neck and
    shoulders under it."""
    f = {k: v.copy() for k, v in f.items()}
    worn = hair.headwear(f, rig.body)
    f["seg_label"][worn], f["seg_conf"][worn] = HAIR_LABEL, 1
    strands = (f["seg_label"] == HAIR_LABEL) & (f["opacity"] > S.logit(0.2)) & (f["seg_conf"] > 0.5)
    if strands.sum() < MIN_HAIR:
        log("finish: too little hair for a shell")
        return f
    shell = hair.build_shell(S.xyz(f)[strands], rig.body)
    hair.save_shell(d.subject, shell, rig.body)
    params = d.subject / "hair.json"
    if not params.exists():
        params.write_text(json.dumps(LONG_HAIR))
    rig.attach(d, rig.body)   # reads the new layer
    log(f"finish: hair shell of {len(shell['V'])} vertices, {int(worn.sum())} splats of headwear on it")
    return f
