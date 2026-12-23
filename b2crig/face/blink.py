"""How far this subject's lids must be driven to shut: MHR's blink was made for its own eyes, not the registered ones."""
from __future__ import annotations

import numpy as np

from ..cameras import Intrinsics, circular_orbit
from . import anatomy as A
from . import splats as S
from .rig import FaceRig
from .workspace import FaceDir, pose_expressions, render

LENS = Intrinsics(700, 260, 4000.0, 4000.0, 350.0, 130.0)
AZIMUTHS = (-25, 0, 25)
AMPLITUDES = np.round(np.arange(0.9, 1.71, 0.1), 2)


def closing_amplitude(f: dict, rig: FaceRig, d: FaceDir, log=print) -> float:
    """The smallest blink amplitude at which the eyeballs, painted green, are gone from the render (or nearly as small as
    they get)."""
    w = d.work / "blink"
    w.mkdir(parents=True, exist_ok=True)
    g = {k: v.copy() for k, v in f.items()}
    eyes = np.isin(g["seg_label"], list(A.EYE_LABEL.values()))
    S.set_rgb(g, np.array([0.0, 1.0, 0.0]), eyes)
    for k in S.rest_keys(g):
        g[k][eyes] = 0
    S.write_ply(w / "green.ply", g)
    amps = np.r_[0, AMPLITUDES]
    posed = rig.pose(pose_expressions(rig.body, [dict.fromkeys(A.BLINK, a) for a in amps]))
    target = np.mean([rig.eye_contour(s).mean(0) for s in A.SIDES], 0)
    images = render(w / "green.ply", w / "render", LENS,
                    [p for az in AZIMUTHS for p in circular_orbit(target, 0.7, 0, 1, az, 0.0) * len(amps)],
                    [f"b{i}_{v}" for v in range(len(AZIMUTHS)) for i in range(len(amps))],
                    cage=(rig.layers(), np.concatenate([posed] * len(AZIMUTHS))))
    im = np.stack(images)[..., :3].astype(float).reshape(len(AZIMUTHS), len(amps), -1, 3)
    green = (im[..., 1] - im[..., [0, 2]].max(-1)).clip(0).sum((0, 2))
    (w / "green.ply").unlink()
    if green[0] == 0:
        raise RuntimeError(f"no eyeball shows in the open eyes (renders in {w})")
    left = 100 * green[1:] / green[0]
    amp = float(AMPLITUDES[np.nonzero(left <= max(left.min() * 1.25, left.min() + 0.3))[0][0]])
    log(f"  the eyes shut at blink {amp:g} ({left[AMPLITUDES == amp][0]:.1f} % of the eyeballs still visible)")
    return amp
