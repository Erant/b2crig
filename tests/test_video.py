"""A video's motion on a subject (motion/video.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from b2crig.motion import io as MI
from b2crig.motion import video as V
from b2crig.rig.mhr import BODY, MHRBody
from b2crig.rig.skeleton import JOINT, ROT, body_index

SUBJECT = Path(__file__).resolve().parents[1] / "work" / "416580" / "mhr.npz"
needs_subject = pytest.mark.skipif(not SUBJECT.exists() or not torch.cuda.is_available(),
                                   reason="bring-up subject not exported / no GPU")


def test_rigid_recovers_a_motion():
    r = np.random.default_rng(0)
    P, R, t = r.normal(size=(5, 9, 3)), Rotation.random(5, random_state=0).as_matrix(), r.normal(size=(5, 3))
    R2, t2 = V._rigid(P, np.einsum("tij,tnj->tni", R, P) + t[:, None], np.linspace(1, 3, 9))
    assert np.abs(R2 - R).max() < 1e-9 and np.abs(t2 - t).max() < 1e-9


def test_a_foot_is_planted_only_while_it_stands():
    x = np.r_[np.zeros(20), np.arange(1, 21) * 10.0, np.full(20, 200.0)]
    s = V._planted(np.c_[x, 0 * x], np.full(60, 0.002), 24.0)   # 10 px a frame = 0.48 m/s
    assert [(a.start < 3, a.stop) for a in s[:1]] == [(True, s[0].stop)] and len(s) == 2
    assert 15 <= s[0].stop <= 22 and 38 <= s[1].start <= 44 and s[1].stop == 60


@needs_subject
def test_a_known_motion_comes_back():
    """A subject waving and stepping sideways, seen by a camera pitched down: the same motion, upright on its floor."""
    body, T, focal = MHRBody(SUBJECT), 60, 1200.0
    params = np.repeat(body.body0.cpu().numpy(), T, 0)
    wave = np.sin(np.linspace(0, 2 * np.pi, T))
    params[:, body_index(ROT["r_shoulder"][2])] += 0.5 * wave
    params[:, body_index(ROT["l_knee"][2])] += 0.4 * wave ** 2
    P = body.pose(torch.as_tensor(params, device="cuda"), hands=True)
    J = P.joints.cpu().numpy().astype(float) + np.linspace(0, 0.3, T)[:, None, None] * [1, 0, 0]
    pitch = Rotation.from_euler("x", np.pi + np.radians(12)).as_matrix()
    centre = J[0, JOINT["pelvis"]]
    fit = {"model_params": np.zeros((T, 204), np.float32), "joints": (J - centre) @ pitch.T + [0, 0, 4.0]}
    fit["model_params"][:, BODY] = params
    m = V.solve(body, fit, focal, 24.0, log=lambda *_: None)
    got = MI.pose(body, m, 0, T)
    G = got.joints.cpu().numpy()
    lean = lambda X: (X[:, JOINT["neck"]] - (X[:, JOINT["r_ankle"]] + X[:, JOINT["l_ankle"]]) / 2)
    angle = np.degrees(np.arccos(np.clip((lean(G) * lean(J)).sum(1) / np.linalg.norm(lean(G), axis=1) / np.linalg.norm(lean(J), axis=1), -1, 1)))
    assert angle.max() < 5                                                          # upright, not leaning by the 12 deg
    assert np.linalg.norm((G - G[:, [JOINT["pelvis"]]]) - (J - J[:, [JOINT["pelvis"]]]), axis=2).max() < 0.12
    assert G[-1, JOINT["pelvis"], 0] - G[0, JOINT["pelvis"], 0] == pytest.approx(0.3, abs=0.05)
    assert abs(np.median(got.verts.cpu().numpy()[..., 1].min(1)) - body.verts_canon[:, 1].min()) < 0.03
