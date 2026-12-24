"""A video's motion on a rigged subject.

`solve` takes the per-frame body fits (SAM-3D-Body on every frame: b2crunner's video steps, or its tools/video_fit) of a
video from a still camera, and the face tracker's result when the subject has a rigged face, and returns a motion for
this subject (motion/io.py) in its own world, standing on its own floor. The person in the video may be someone else.

1. The video's joint angles go onto the subject's skeleton as they are: both are MHR. The root is the rigid motion that
   puts the posed subject's joints on the video's, at one scale for the clip.
2. With a face track, neck and head turn until the head agrees with the tracker, which sees it far better than the
   body fit does (9 deg apart on the test clip).
3. Gauss-Newton on the limb and spine angles brings the joints back onto the video's in the image (wrists and ankles
   13-16 px off -> 2-3), with ankles and toes that stand still in the image held in place.
4. The world is the plane the feet stand on.

Not handled: a moving camera (its motion becomes the subject's), more than one person, feet that never touch the floor.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from ..rig.mhr import BODY, MHRBody
from ..rig.skeleton import JOINT, ROT, body_index
from . import io as MI

SMOOTH_SECONDS = 1 / 24
TORSO = ("pelvis", "spine1", "spine3", "r_hip", "l_hip")
BONES = (("r_hip", "r_knee"), ("r_knee", "r_ankle"), ("l_hip", "l_knee"), ("l_knee", "l_ankle"), ("r_shoulder", "r_elbow"),
         ("l_shoulder", "l_elbow"), ("pelvis", "neck"))
TOES = {"r_toe": 22, "l_toe": 6}
# joints brought back onto the video's: weight
TARGETS = {"head": 1.5, "r_shoulder": .6, "l_shoulder": .6, "r_elbow": 1, "l_elbow": 1, "r_wrist": 1.5, "l_wrist": 1.5,
           "r_hip": .5, "l_hip": .5, "r_knee": 1, "l_knee": 1, "r_ankle": 2, "l_ankle": 2, "r_toe": 2, "l_toe": 2}
FEET = ("r_ankle", "l_ankle", "r_toe", "l_toe")
FOOT_JOINTS = ((20, 21, 22, 23, 24), (4, 5, 6, 7, 8))
LIMBS = ("spine1", "spine3", "r_clavicle", "l_clavicle", "r_shoulder", "l_shoulder", "r_elbow", "l_elbow", "r_hip", "l_hip",
         "r_knee", "l_knee", "r_ankle", "l_ankle")
ANGLE_PRIOR, ROOT_PRIOR = 0.35, 0.2     # rad, metres: how far step 3 may move things
JOINT_SIGMA, DEPTH_WEIGHT = 0.02, 0.35  # metres; a joint's depth counts a third of its place in the image
STILL_SPEED, STILL_SECONDS = 0.25, 0.2  # m/s across the image; a foot is planted from this long on
STILL_DRIFT = 0.1                       # metres, start to end of such a stretch
LEAN_PRIOR = 0.03                       # rad: how far the floor may lean off the body's own upright where the feet do not say
CHUNK = 128
STEP = 1e-2                             # rad or metres, finite differences


class _Poser:
    def __init__(self, body: MHRBody, expr: np.ndarray):
        self.body, self.expr = body, torch.as_tensor(expr, dtype=torch.float32, device=body.device)

    def __call__(self, params: np.ndarray, *fields: str) -> list[np.ndarray]:
        out = [[] for _ in fields]
        with torch.no_grad():
            for i in range(0, len(params), CHUNK):
                b = torch.as_tensor(params[i:i + CHUNK], dtype=torch.float32, device=self.body.device)
                P = self.body.pose(b, expr=self.expr[i:i + CHUNK], hands=True)
                for o, f in zip(out, fields):
                    o.append(getattr(P, f).cpu().numpy().astype(float))
        return [np.concatenate(o) for o in out]

    def joints(self, params: np.ndarray) -> np.ndarray:
        return self(params, "joints")[0]


def _rigid(P: np.ndarray, Q: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """[T, n, 3] twice -> R [T, 3, 3], t [T, 3] with R P + t closest to Q."""
    w = w / w.sum()
    mp, mq = np.einsum("n,tnj->tj", w, P), np.einsum("n,tnj->tj", w, Q)
    U, _, Vt = np.linalg.svd(np.einsum("tni,n,tnj->tij", P - mp[:, None], w, Q - mq[:, None]))
    V, Ut = Vt.transpose(0, 2, 1), U.transpose(0, 2, 1)
    D = np.stack([np.ones(len(P)), np.ones(len(P)), np.sign(np.linalg.det(V @ Ut))], 1)
    R = (V * D[:, None]) @ Ut
    return R, mq - np.einsum("tij,tj->ti", R, mp)


def _smooth_rotations(R: np.ndarray, sigma: float) -> np.ndarray:
    q = Rotation.from_matrix(R).as_quat()
    q *= np.sign(np.cumprod(np.r_[1.0, np.sign((q[1:] * q[:-1]).sum(1) + 1e-12)]))[:, None]   # one hemisphere
    return Rotation.from_quat(gaussian_filter1d(q, sigma, axis=0, mode="nearest")).as_matrix()


def _normal_step(J: np.ndarray, r: np.ndarray, x: np.ndarray, prior: np.ndarray) -> np.ndarray:
    """One Gauss-Newton step per frame, `prior` the inverse variance of x: J [T, m, k], r [T, m], x [T, k]."""
    A = np.einsum("tki,tkj->tij", J, J) + np.diag(prior)
    return np.linalg.solve(A, (np.einsum("tki,tk->ti", J, r) + prior * x)[..., None])[..., 0]


def _slope(residual, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = residual(x)
    J = np.empty((*r.shape, x.shape[1]))
    for k in range(x.shape[1]):
        y = x.copy()
        y[:, k] += STEP
        J[:, :, k] = (residual(y) - r) / STEP
    return r, J


def solve(body: MHRBody, fit, focal: float, fps: float, face=None, log=print) -> MI.Motion:
    """`fit`: model_params [T, 204] and joints [T, J, 3] in the camera's frame (OpenCV axes, metres). `focal` in pixels,
    the principal point in the middle. `face`: (track.Track, FaceRig, the subject's blink amplitude)."""
    T, smooth = len(fit["joints"]), SMOOTH_SECONDS * fps
    params = gaussian_filter1d(fit["model_params"][:, BODY].astype(float), smooth, axis=0, mode="nearest")
    seen = fit["joints"].astype(float)
    expr = body.expr.cpu().numpy().repeat(T, 0)
    if face is not None:
        from ..face.drive import expression
        track, rig, blink = face
        expr = expr + expression(track, rig, blink)
    pose = _Poser(body, expr)

    # one scale for the clip: the video's person at the subject's size
    J = pose.joints(params)
    length = lambda X: np.stack([np.linalg.norm(X[:, JOINT[a]] - X[:, JOINT[b]], axis=1) for a, b in BONES], 1)
    scale = float(np.median(length(J) / length(seen)))
    seen = seen * scale

    fitted = [k for k in JOINT if "wrist" not in k]
    ids, weight = [JOINT[k] for k in fitted], np.array([3.0 if k in TORSO else 1.0 for k in fitted])
    pivot = body.joints_canon[JOINT["pelvis"]].astype(float)

    def root(J):
        """x_camera = R (x - pivot) + p"""
        R, t = _rigid(J[:, ids], seen[:, ids], weight)
        p = np.einsum("tij,j->ti", R, pivot) + t
        return _smooth_rotations(R, smooth), np.c_[gaussian_filter1d(p[:, :2], smooth, axis=0, mode="nearest"),
                                                   gaussian_filter1d(p[:, 2:], 3 * smooth, axis=0, mode="nearest")]
    R, p = root(J)
    if face is not None:
        params, turned = _head_to_tracker(params, R, pose, track, rig.head_joint, body, smooth)
        log(f"video motion: head {turned[0]:.1f} deg off the face tracker, {turned[1]:.1f} after")
        R, p = root(pose.joints(params))
    params, p, px = _limbs_to_video(params, R, p, pose, seen, pivot, focal, fps, smooth)
    log(f"video motion: {T} frames, scale {scale:.3f}, joints {px[0]:.1f} px off the video's, {px[1]:.1f} after (median)")

    G, height, pitch = _floor(body, pose(params, "verts")[0], seen, R, p, pivot, fps)
    log(f"video motion: camera pitch {pitch:.1f} deg")
    # subject world: on its own floor, starting where it stands
    t = np.array([0.0, body.verts_canon[:, 1].min() - height, 0.0])
    t[[0, 2]] = pivot[[0, 2]] - (G @ p[0])[[0, 2]]
    m = {"body_params": params.astype(np.float32), "expr": expr.astype(np.float32), "fps": float(fps), "hands": True,
         "root_R": (G @ R).astype(np.float32), "root_t": (p @ G.T + t - pivot).astype(np.float32),
         "root_c": pivot.astype(np.float32)}
    if face is not None:
        m["gaze"] = (track.gaze * [1, 0]).astype(np.float32)   # the irises carry no vertical gaze (face/drive.py)
    return MI.Motion(m)


def _head_to_tracker(params, R, pose, track, head: int, body, smooth):
    """Step 2: extra neck and head rotation, faded out where the tracker saw no face."""
    dofs = [body_index(i) for k in ("neck", "head") for i in ROT[k]]
    rest = body.pose().rots[0, head].cpu().numpy().astype(float)

    def off(x):
        b = params.copy()
        b[:, dofs] += x
        H = np.einsum("tij,tjk,lk->til", R, pose(b, "rots")[0][:, head], rest)
        return Rotation.from_matrix(np.einsum("tij,tkj->tik", track.rotation, H)).as_rotvec()
    degrees = lambda e: float(np.degrees(np.median(np.linalg.norm(e, axis=1)[track.found])))
    x, prior = np.zeros((len(params), 6)), np.full(6, 0.02)
    before = degrees(off(x))
    for _ in range(4):
        r, J = _slope(off, x)
        x = x - _normal_step(J, r, x, prior)
    after = degrees(off(x))
    sure = gaussian_filter1d(track.found.astype(float), 2 * smooth)
    out = params.copy()
    out[:, dofs] += gaussian_filter1d(np.clip(x, -0.7, 0.7) * sure[:, None], smooth, axis=0)
    return out, (before, after)


def _planted(uv: np.ndarray, metres_per_px: np.ndarray, fps: float) -> list[slice]:
    """Stretches of a clip in which an image point stands still."""
    v = np.linalg.norm(np.gradient(gaussian_filter1d(uv, 1.5, axis=0), axis=0), axis=1) * metres_per_px * fps
    edge = np.flatnonzero(np.diff(np.r_[False, v < STILL_SPEED, False].astype(int)))
    drift = lambda a, b: np.linalg.norm((uv[b - 1] - uv[a]) * metres_per_px[a])   # a slow glide is not standing
    return [slice(a, b) for a, b in zip(edge[::2], edge[1::2]) if b - a >= round(STILL_SECONDS * fps) and drift(a, b) < STILL_DRIFT]


def _limbs_to_video(params, R, p, pose, seen, pivot, focal, fps, smooth):
    """Step 3. -> params, p, median distance in the image before and after"""
    ids = [{**JOINT, **TOES}[k] for k in TARGETS]
    w = np.array(list(TARGETS.values()), float)[:, None]
    target = seen[:, ids].copy()
    for j in (list(TARGETS).index(k) for k in FEET):
        for s in _planted(target[:, j, :2] / target[:, j, 2:] * focal, target[:, j, 2] / focal, fps):
            target[s, j] = np.median(target[s, j], 0)
    target = gaussian_filter1d(target, smooth, axis=0, mode="nearest")
    dofs = [body_index(i) for k in LIMBS for i in ROT[k] if i is not None]
    n = len(dofs)
    prior = 1 / np.r_[np.full(n, ANGLE_PRIOR), np.full(3, ROOT_PRIOR)] ** 2

    def at(x):
        b = params.copy()
        b[:, dofs] += x[:, :n]
        return b, p + x[:, n:]

    def camera(x):
        b, q = at(x)
        return np.einsum("tij,tvj->tvi", R, pose.joints(b)[:, ids] - pivot) + q[:, None]

    def residual(x):
        X = camera(x)
        across = (X - target * (X[..., 2:] / target[..., 2:]))[..., :2]
        depth = (X[..., 2:] - target[..., 2:]) * DEPTH_WEIGHT
        return (np.concatenate([across, depth], 2) * w).reshape(len(X), -1) / JOINT_SIGMA
    pixels = lambda X: float(np.median(np.linalg.norm(X[..., :2] / X[..., 2:] - target[..., :2] / target[..., 2:], axis=2)) * focal)
    x = np.zeros((len(params), n + 3))
    before = pixels(camera(x))
    for _ in range(6):
        r, J = _slope(residual, x)
        x = x - _normal_step(J, r, x, prior)
    x = gaussian_filter1d(x, 0.7 * smooth, axis=0, mode="nearest")
    return *at(x), (before, pixels(camera(x)))


def _stance(J: np.ndarray) -> np.ndarray:
    """[T, J, 3] -> [T, 3, 3], columns: ankles to neck, right to left square to it, and their cross product."""
    up = J[:, JOINT["neck"]] - (J[:, JOINT["r_ankle"]] + J[:, JOINT["l_ankle"]]) / 2
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    side = J[:, JOINT["l_hip"]] - J[:, JOINT["r_hip"]]
    side -= (side * up).sum(1, keepdims=True) * up
    side /= np.linalg.norm(side, axis=1, keepdims=True)
    return np.stack([up, side, np.cross(up, side)], 2)


def _floor(body, verts, seen, R, p, pivot, fps):
    """Step 4. -> camera to world axes, the floor's height along the world's y, the camera's pitch in degrees"""
    T = np.arange(len(verts))
    low = []
    for joints in FOOT_JOINTS:
        sole = np.unique(body.skin[0][np.isin(body.skin[1], joints) & (body.skin[2] > 0.5)])
        X = np.einsum("tij,tvj->tvi", R, verts[:, sole] - pivot) + p[:, None]
        low.append(X[T, X[..., 1].argmax(1)])   # the camera's y points down
    low = np.concatenate(low)
    # a person who hardly moves their feet does not say how the floor lies: there it is square to how they stand
    # in the capture, where the line from the ankles to the neck is a few degrees off the vertical
    upright = np.median(_stance(seen) @ _stance(body.joints_canon[None].astype(float))[0].T @ [0, 1, 0], 0)
    lean = -upright[[0, 2]] / upright[1]
    A = np.c_[low[:, [0, 2]] - low[:, [0, 2]].mean(0), np.ones(len(low))]
    sure = np.diag(np.r_[np.full(2, (0.02 / LEAN_PRIOR) ** 2 * fps / 2), 0.0])   # half a second of frames says one thing
    keep = np.ones(len(low), bool)
    for _ in range(6):
        a, b = A[keep], low[keep, 1]
        n = np.linalg.solve(a.T @ a + sure, a.T @ b + sure @ np.r_[lean, 0.0])
        off = low[:, 1] - A @ n
        near = (off > -0.02) & (off < 0.06)
        if near.sum() < 3:
            break
        keep = near
    up = np.array([n[0], -1.0, n[1]])
    up /= np.linalg.norm(up)
    z = up * up[2] - [0, 0, 1]     # the world's z: from the subject to the camera
    z /= np.linalg.norm(z)
    G = np.stack([np.cross(up, z), up, z])
    on_floor = np.array([*low[:, [0, 2]].mean(0), n[2]])[[0, 2, 1]]
    return G, float(up @ on_floor), float(np.degrees(np.arcsin(-up[2])))
