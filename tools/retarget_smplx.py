"""Retarget an AMASS SMPL-X motion (e.g. DanceDB), a Kimodo SOMA motion or a Mixamo FBX onto a subject's MHR body ->
motion npz (root_R form).

    .venv/bin/python tools/retarget_smplx.py work/<subject> SOURCE.npz OUT.npz [--t0 S] [--dur S] [--fps 30]
        [--also-fps 16] [--iters 500] [--smooth 1] [--twist 0.01] [--no-fingers] [--device cuda]

SOURCE is an AMASS SMPL-X file, a Kimodo-SOMA NPZ (`posed_joints` + `global_rot_mats`, b2crig/motion/soma.py) or a
Mixamo FBX (b2crig/motion/mixamo.py).
1. The source skeleton (SMPL-X FK, b2crig/motion/smplx.py; Kimodo's joints as they are; the FBX's bones), Y-up,
   yawed so the window's mean facing is +Z (the subject's front).
2. Per-frame IK through the differentiable MHR model (motion/retarget.ik_to_targets): the named rotation DOFs, a
   small correction of the source's root rotation (about the canonical pelvis, applied after the forward) and a
   root translation. Proportion-free targets: bone DIRECTIONS (limbs, hand direction and palm width line, hip and
   shoulder lines, neck, torso, clavicles) plus rest-relative world orientations of the pelvis, chest and head
   against MHR's zero pose (both rigs stand upright facing +Z at rest; the limbs differ, T- vs A-pose, so they only
   get directions). The torso, neck and clavicle lines are rest-relative in their parent bone's frame; the feet are
   rest-relative to the subject's own standing foot (its capture's pitch: a flat shoe stands flatter than MHR's
   zero-pose foot). The root path
   is the mid-hip point, scaled by the rigs' standing hip heights. Twist DOFs are pulled to neutral (--twist), the
   elbows/knees guarded against hyperextension and the limb capsules kept apart. A source with finger chains
   (Kimodo SOMA, Mixamo) also drives MHR's fingers: every phalanx direction (knuckle to tip, the thumb from its CMC)
   within MHR's own finger limits (their flexion starting half-curled: motion/retarget.FINGER_CURL), and the motion
   animates the hand slots (`hands`). SMPL-X sources have no fingertips, so their fingers keep the subject's canonical
   hands. tools/motion_audit.py checks the result (mesh damage, limits,
   collisions, tracking against this source).
3. Foot-contact clean-up (b2crig/motion/retarget.contact_cleanup).
`--also-fps 16` also writes OUT_16.npz, resampled for 16 fps WAN clips.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from b2crig.motion import io as MI  # noqa: E402
from b2crig.motion import smplx as SX  # noqa: E402
from b2crig.motion import mixamo  # noqa: E402
from b2crig.motion import soma  # noqa: E402
from b2crig.motion import rom  # noqa: E402
from b2crig.motion.retarget import contact_cleanup, ik_to_targets  # noqa: E402
from b2crig.rig.mhr import MHRBody  # noqa: E402
from b2crig.rig.skeleton import FINGERS, JOINT  # noqa: E402

M_TOE = {"r": 24, "l": 8}
M_HAND = {"r": {"wrist": 42, "middle": 52, "index": 56, "pinky": 44},
          "l": {"wrist": 78, "middle": 88, "index": 92, "pinky": 80}}


def bone_pairs(s: dict = SX.J) -> list[tuple[tuple[int, int], tuple[int, int], float]]:
    """((source a, b), (mhr a, b), weight): direction of b - a. `s`: the source's joint name -> index (Skel.J)."""
    m = JOINT
    out = [((s["pelvis"], s["neck"]), (m["pelvis"], m["neck"]), 2.0),
           ((s["neck"], s["head"]), (m["neck"], m["head"]), 1.0),
           ((s["r_hip"], s["l_hip"]), (m["r_hip"], m["l_hip"]), 2.0),
           ((s["r_shoulder"], s["l_shoulder"]), (m["r_shoulder"], m["l_shoulder"]), 2.0),
           ((s["spine3"], s["r_shoulder"]), (m["spine3"], m["r_shoulder"]), 2.0),   # the clavicles (rest-relative)
           ((s["spine3"], s["l_shoulder"]), (m["spine3"], m["l_shoulder"]), 2.0)]
    for f in ("r", "l"):
        out += [((s[f"{f}_hip"], s[f"{f}_knee"]), (m[f"{f}_hip"], m[f"{f}_knee"]), 2.0),
                ((s[f"{f}_knee"], s[f"{f}_ankle"]), (m[f"{f}_knee"], m[f"{f}_ankle"]), 2.0),
                ((s[f"{f}_ankle"], s[f"{f}_foot"]), (m[f"{f}_ankle"], M_TOE[f]), 1.0),
                ((s[f"{f}_shoulder"], s[f"{f}_elbow"]), (m[f"{f}_shoulder"], m[f"{f}_elbow"]), 2.0),
                ((s[f"{f}_elbow"], s[f"{f}_wrist"]), (m[f"{f}_elbow"], m[f"{f}_wrist"]), 2.0),
                ((s[f"{f}_wrist"], s[f"{f}_middle1"]), (M_HAND[f]["wrist"], M_HAND[f]["middle"]), 1.0),
                ((s[f"{f}_pinky1"], s[f"{f}_index1"]), (M_HAND[f]["pinky"], M_HAND[f]["index"]), 1.0)]
    return out


def finger_pairs(s: dict) -> list[tuple[tuple[int, int], tuple[int, int], float]]:
    """Every phalanx: ((source a, b), (mhr a, b), weight), or [] when the source has no finger chains. MHR has no
    metacarpal joints but the pinky's fixed carpal one, so the fingers start at the knuckle; the thumb's metacarpal
    runs from its CMC (60) to its MCP (62) past MHR's short second CMC segment (61)."""
    out = []
    for side in "rl":
        if f"{side}_thumb_tip" not in s:
            return []
        for f in ("index", "middle", "ring", "pinky"):
            src, mhr = [s[f"{side}_{f}_{k}"] for k in ("mcp", "pip", "dip", "tip")], FINGERS[f"{side}_{f}"]
            out += [((src[i], src[i + 1]), (mhr[i], mhr[i + 1]), 1.0) for i in range(3)]
        src = [s[f"{side}_thumb_{k}"] for k in ("cmc", "mcp", "ip", "tip")]
        cmc, _, mcp, ip, tip = FINGERS[f"{side}_thumb"]
        out += [((src[0], src[1]), (cmc, mcp), 1.0), ((src[1], src[2]), (mcp, ip), 1.0), ((src[2], src[3]), (ip, tip), 1.0)]
    return out


REST_RELATIVE = (0, 1, 4, 5)   # bone_pairs() indices: pelvis->neck, neck->head, spine3->shoulders
REST_PARENT = {0: "pelvis", 1: "spine3", 4: "spine3", 5: "spine3"}   # the source bones they move in


def min_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """[T, 3, 3] rotations taking the unit vector a [3] to each unit b [T, 3] by the shortest arc."""
    v = np.cross(a, b); c = b @ a
    K = np.zeros((len(b), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -v[:, 2], v[:, 1], v[:, 2], -v[:, 0], -v[:, 1], v[:, 0]
    return np.eye(3) + K + K @ K / (1 + c)[:, None, None]


ORIENT = [("pelvis", JOINT["pelvis"], 2.0), ("spine3", JOINT["spine3"], 1.0), ("head", JOINT["head"], 1.0)]


def standing_foot(Jz: np.ndarray, Jc: np.ndarray, ankle: int, ball: int, lift: float = 0.0,
                  heading: np.ndarray | None = None) -> np.ndarray:
    """The foot's unit ankle->ball direction standing flat: the zero pose's heading (Jz, facing +Z) at the pitch of
    the subject's capture (Jc, standing on the floor in its own shoes), raised by `lift` (rad). MHR's zero-pose foot
    points 21-26 deg below horizontal; the crew subjects' flat work boots stand at 9-11, fighter1's heeled boots at
    21-23, the brawler ring girls' stilettos at 31-32 (GaussGame)."""
    m, c = Jz[ball] - Jz[ankle], Jc[ball] - Jc[ankle]
    # The heading is the source rest foot's when given: MHR's zero-pose foot splays ~6 deg outward on every subject,
    # which turning by the source's ankle rotation would add to the source's own toe-out (GaussGame).
    h = (heading if heading is not None else m) * np.array([1.0, 0.0, 1.0])
    h /= np.linalg.norm(h)
    e = np.arcsin(np.clip(c[1] / np.linalg.norm(c), -1, 1)) + lift
    return h * np.cos(e) + np.array([0.0, np.sin(e), 0.0])


def planted_pitch(sk: SX.Skel, Sj: np.ndarray, Sr: np.ndarray, side: str, floor: float) -> float:
    """The source foot's pitch from its rest while planted (rad, negative = toes down; 0 when it is never planted):
    the median over the frames its ball (ToeBase / SMPL-X foot) is on the floor and still. Mixamo's female catwalks
    and sexy walk stand on the balls of their feet as if in heels, 21-33 deg below the bind pose's foot (its flat
    walks 0-2)."""
    SJ = sk.J
    a, b = SJ[f"{side}_ankle"], SJ[f"{side}_foot"]
    d0 = sk.rest_joints[b] - sk.rest_joints[a]
    d0 = d0 / np.linalg.norm(d0)
    rest_h = sk.rest_joints[b, 1] - (sk.rest_joints[SJ["pelvis"], 1] - sk.rest_pelvis_height)
    speed = np.r_[0.0, np.linalg.norm(np.diff(Sj[:, b][:, [0, 2]], axis=0), axis=1)] * sk.fps
    on = (Sj[:, b, 1] < floor + rest_h + 0.02) & (speed < 0.2)
    if on.sum() < max(5, 0.05 * len(Sj)):
        return 0.0
    d = Sr[on, a] @ d0
    return float(np.median(np.arcsin(np.clip(d[:, 1], -1, 1))) - np.arcsin(d0[1]))


def facing(J: np.ndarray) -> np.ndarray:
    """Rotation about +Y turning a standing body's joints J (its hips line) to face +Z."""
    d = J[JOINT["l_hip"]] - J[JOINT["r_hip"]]
    return Rotation.from_rotvec([0, np.arctan2(d[2], d[0]), 0]).as_matrix()


def yaw_to_front(R: np.ndarray) -> np.ndarray:
    """Rotation about +Y taking the mean horizontal facing (pelvis z axis) of R [T, 3, 3] to +Z."""
    f = R[:, :, 2].mean(0)
    a = np.arctan2(f[0], f[2])
    return Rotation.from_rotvec([0, -a, 0]).as_matrix()


def build_targets(body: MHRBody, sk: SX.Skel, verbose: bool = True, fingers: bool = True) -> dict:
    """The IK targets for a source skeleton: bone directions dS [T, P, 3] with (ma, mb, wb), orientations Rt
    [T, O, 3, 3] with (oj, wo), the root path pel_t [T, 3]
    (of the mid-hip point, path_joints), the source's root rotations R0 [T, 3, 3] and, for a source with finger
    chains (and `fingers`), the finger directions `fingers` = (dF [T, F, 3], (fa, fb, wf)), else None."""
    dev = body.device
    T = len(sk.joints)
    SJ = sk.J
    Y = yaw_to_front(sk.rots[:, SJ["pelvis"]])
    Sj = sk.joints @ Y.T
    Sr = np.einsum("ij,tkjl->tkil", Y, sk.rots)
    # Root path = the MID-HIP point (where the legs attach), horizontal relative to frame 0 and vertical above the
    # floor, scaled by the rigs' STANDING hip heights (straight legs over their soles: MHR's zero pose, SMPL-X's rest).
    # (The pelvis joints do not correspond: SMPL-X's sits ~10 cm above its hips, MHR's 1.6 cm; and the capture
    # canonical stands with its legs apart, hips 7.6 cm under their straight height on b24be4. Scaling the pelvis
    # height by rest pelvis heights (0.92 there, for legs 12% LONGER than the dancer's) sank every planted foot 4-10 cm
    # into the floor, and the contact clean-up then folded the knee to lift it back out.)
    # The zero pose keeps the capture's global rotation, so it faces where the subject stood: up to 18 deg off +Z
    # (the brawlers). Its directions and orientations are the rest the targets are relative to, so they are turned to
    # face +Z, and the root rotation starts from the source's turned by the same (Yz, below). Taken as it was, the
    # pelvis, chest and head held the capture's yaw against limbs aimed straight ahead: the walk went sideways to
    # the way the body faced, one foot turned out.
    with torch.no_grad():
        Pz = body.pose(torch.zeros(1, 130, device=dev))
    Jc, Vz = Pz.joints[0].cpu().numpy(), Pz.verts[0].cpu().numpy()
    Yz = facing(Jc)
    Jc, Vz = Jc @ Yz.T, Vz @ Yz.T
    Rs = sk.rest_joints
    mid = lambda J, r, l: (J[r] + J[l]) / 2
    stand_m = mid(Jc, JOINT["r_hip"], JOINT["l_hip"])[1] - Vz[:, 1].min()
    stand_s = mid(Rs, SJ["r_hip"], SJ["l_hip"])[1] - (Rs[SJ["pelvis"], 1] - sk.rest_pelvis_height)
    k = stand_m / stand_s
    J0 = body.joints_canon
    hip0 = J0[[JOINT["r_hip"], JOINT["l_hip"]]].mean(0)
    floor_m = float(body.verts_canon[:, 1].min())
    hs = Sj[:, [SJ["r_hip"], SJ["l_hip"]]].mean(1)
    floor_s = sk.floor if sk.floor is not None else float(np.percentile(Sj[:, [SJ["l_foot"], SJ["r_foot"]], 1].min(1), 2)) - 0.02
    pel_t = np.stack([hip0[0] + k * (hs[:, 0] - hs[0, 0]), floor_m + k * (hs[:, 1] - floor_s),
                      hip0[2] + k * (hs[:, 2] - hs[0, 2])], 1)
    if verbose:
        print(f"retarget: {T} frames, leg scale {k:.3f}, floor {floor_s:.3f} m")
    pairs = bone_pairs(SJ)
    sa = np.array([p[0][0] for p in pairs]); sb = np.array([p[0][1] for p in pairs])
    ma = torch.as_tensor([p[1][0] for p in pairs], device=dev); mb = torch.as_tensor([p[1][1] for p in pairs], device=dev)
    wb = torch.as_tensor([p[2] for p in pairs], dtype=torch.float32, device=dev)
    dS = Sj[:, sb] - Sj[:, sa]
    dS = dS / np.linalg.norm(dS, axis=-1, keepdims=True)
    # The torso, neck and clavicle lines are rest-relative: the rigs place spine3 / neck / head / shoulders differently
    # (constant offsets), so world directions cannot be matched, and without a clavicle target the IK swung both
    # clavicles forward ~50 deg to aim the arms (the shoulder line does not see a symmetric protraction): hunched,
    # rolled-forward shoulders and a stretched neck. Target = the MHR REST (zero pose, neutral clavicles; not the
    # capture pose, whose raised arms lift them) direction turned by the source's minimal rotation from its rest
    # direction to the current one, taken IN THE PARENT BONE'S FRAME and carried to world by the parent's rotation.
    # (A world-frame shortest arc breaks on a turning body: for a half turn it flips a sideways vector over the top
    # instead of round the vertical, which pinched both shoulder blades together at ~-1 rad clavicle and tilted the
    # neck, on every half turn of the DanceDB clips.)
    for i in REST_RELATIVE:
        d0 = Rs[sb[i]] - Rs[sa[i]]; d0 = d0 / np.linalg.norm(d0)
        m0 = Jc[int(mb[i])] - Jc[int(ma[i])]; m0 = m0 / np.linalg.norm(m0)
        Rp = Sr[:, SJ[REST_PARENT[i]]]                               # source parent, rest-relative world rotation
        dl = np.einsum("tji,tj->ti", Rp, dS[:, i])                   # current direction in the parent's rest frame
        dS[:, i] = np.einsum("tij,tjk,k->ti", Rp, min_rotation(d0, dl), m0)
    # The feet are rest-relative too: the subject's own standing foot (standing_foot) turned by the source ankle's
    # rotation from where the source's foot stands planted (planted_pitch: its rest, for most). As world directions
    # the source's ankle->ball line (a different landmark, steeper on Mixamo) pitched the foot: fighter1 stood with
    # her heels 5-6 cm up, and against MHR's zero-pose foot the flat-booted crew stood 12-15 deg on their toes (heels
    # 2.7-4.6 cm up in mx_idle). From the bind pose, a catwalk's heel-height stance added to the subject's own: the
    # barefoot and flat-booted brawlers walked on tiptoe, the ring girls' stilettos stood 63-65 deg steep. (A source
    # that tiptoes all the time is flattened with them.)
    lifts = {}
    for f in "rl":
        i = next(k for k, p in enumerate(pairs) if p[1] == (JOINT[f"{f}_ankle"], M_TOE[f]))
        lifts[f] = -min(planted_pitch(sk, Sj, Sr, f, floor_s), 0.0)
        m0 = standing_foot(Jc, body.joints_canon @ Yz.T, JOINT[f"{f}_ankle"], M_TOE[f], lifts[f],
                           heading=Rs[SJ[f"{f}_foot"]] - Rs[SJ[f"{f}_ankle"]])
        dS[:, i] = Sr[:, SJ[f"{f}_ankle"]] @ m0
    if verbose and max(lifts.values()) > np.radians(2):
        print("retarget: planted feet stand " + ", ".join(f"{f} {np.degrees(v):.0f}" for f, v in lifts.items())
              + " deg toes-down from the source's rest: taken as flat")
    dS = torch.as_tensor(dS, dtype=torch.float32, device=dev)
    # rest-relative orientation targets: R_m(t) = R_s(t) R_m(rest). The rest is MHR's zero pose (upright, like the
    # source's), not the capture canonical: its head/chest tilt (3-18 deg) would be carried into every frame.
    with torch.no_grad():
        Rm0 = torch.as_tensor(Yz, dtype=torch.float32, device=dev) @ body.pose(rom.to_body({}, body.body0)).rots[0]
    oj = [o[1] for o in ORIENT]
    Rt = torch.as_tensor(np.stack([Sr[:, SJ[o[0]]] for o in ORIENT], 1), dtype=torch.float32, device=dev) @ Rm0[oj][None]
    wo = torch.as_tensor([o[2] for o in ORIENT], dtype=torch.float32, device=dev)

    # Fingers: world phalanx directions, like the limbs (proportion-free; both rigs' zero-pose fingers are straight).
    fp = finger_pairs(SJ) if fingers else []
    fing = None
    if fp:
        fa_s = np.array([p[0][0] for p in fp]); fb_s = np.array([p[0][1] for p in fp])
        dF = Sj[:, fb_s] - Sj[:, fa_s]
        dF = torch.as_tensor(dF / np.linalg.norm(dF, axis=-1, keepdims=True), dtype=torch.float32, device=dev)
        fing = (dF, (torch.as_tensor([p[1][0] for p in fp], device=dev), torch.as_tensor([p[1][1] for p in fp], device=dev),
                     torch.as_tensor([p[2] for p in fp], dtype=torch.float32, device=dev)))
        # Fist closure: each fingertip's distance to the palm (a point 55% of the way from the wrist to the middle
        # knuckle) in hand lengths (wrist to middle knuckle), as the source has it; direction targets alone leave MHR's
        # fingers curled back at their knuckles with a gap to the palm.
        pc, clo = [], []
        for side in "rl":
            sw, sm = Sj[:, SJ[f"{side}_wrist"]], Sj[:, SJ[f"{side}_middle_mcp"]]
            L = np.linalg.norm(sm - sw, axis=-1)
            pt = sw + 0.55 * (sm - sw)
            for f in ("index", "middle", "ring", "pinky"):
                clo.append(np.linalg.norm(Sj[:, SJ[f"{side}_{f}_tip"]] - pt, axis=-1) / L)
            pc += [(JOINT[f"{side}_wrist"], FINGERS[f"{side}_middle"][0], FINGERS[f"{side}_{f}"][3]) for f in ("index", "middle", "ring", "pinky")]
        clo = np.stack(clo, 1)
        # Mixamo's fingers and palm are proportioned differently from MHR's: its fist's ~0.5 hand lengths is an open
        # fist on MHR (the tips never reach the palm). When the source's fingers are curled in (mean ratio < 0.9)
        # aim at up to half of it, near the palm's surface.
        fist = np.clip((0.9 - np.stack([clo[:, :4].mean(1)] * 4 + [clo[:, 4:].mean(1)] * 4, 1)) / 0.4, 0, 1)
        clo = clo * (1 - 0.5 * fist)
        fing += ((torch.as_tensor(clo, dtype=torch.float32, device=dev),
                  torch.as_tensor(pc, dtype=torch.long, device=dev)),)
    return dict(dS=dS, bones=(ma, mb, wb), Rt=Rt, orient=(oj, wo), pel_t=pel_t, R0=Sr[:, SJ["pelvis"]] @ Yz,
                path_joints=(JOINT["r_hip"], JOINT["l_hip"]), radii=rom.capsule_radii(Vz, Jc, body.skin), fingers=fing)


def solve_ik(body: MHRBody, sk: SX.Skel, iters: int, verbose: bool = True, w_smooth: float = 1.0,
             w_twist: float = 0.01, fingers: bool = True) -> MI.Motion:
    t = build_targets(body, sk, verbose, fingers)
    return ik_to_targets(body, t["dS"], t["bones"], t["Rt"], t["orient"], t["pel_t"], t["R0"], sk.fps, iters,
                         verbose=verbose, neutral=True, w_smooth=w_smooth, w_twist=w_twist, path_joints=t["path_joints"],
                         radii=t["radii"], fingers=t["fingers"])


def load_source(path: str | Path, fps_out: float, t0: float = 0.0, dur: float | None = None) -> SX.Skel:
    """An AMASS SMPL-X file, a Kimodo-SOMA NPZ or a Mixamo FBX as a source skeleton."""
    if mixamo.is_mixamo(path):
        return mixamo.load_mixamo(path, fps_out=fps_out, t0=t0, dur=dur)
    if soma.is_kimodo(path):
        return soma.load_kimodo(path, fps_out=fps_out, t0=t0, dur=dur)
    return SX.load_amass(path, fps_out=fps_out, t0=t0, dur=dur)


def resample_motion(d: dict, fps_out: float) -> dict:
    fps = float(d["fps"])
    T = len(d["body_params"])
    t_in = np.arange(T) / fps
    t_out = np.arange(int(np.floor(t_in[-1] * fps_out)) + 1) / fps_out
    lin = lambda a: np.stack([np.interp(t_out, t_in, a.reshape(T, -1)[:, j]) for j in range(a.reshape(T, -1).shape[1])], 1).reshape(len(t_out), *a.shape[1:])
    out = {k: v for k, v in d.items()}
    for k in ("body_params", "expr", "root_t", "root_world", "ankle_r", "ankle_l"):
        if k in d:
            out[k] = lin(np.asarray(d[k])).astype(np.float32)
    out["root_R"] = Slerp(t_in, Rotation.from_matrix(d["root_R"]))(t_out).as_matrix().astype(np.float32)
    out["fps"] = fps_out
    out["t"] = t_out
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("subject", type=Path)
    ap.add_argument("source", type=Path, help="AMASS SMPL-X npz, Kimodo-SOMA npz or Mixamo FBX")
    ap.add_argument("out", type=Path)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--dur", type=float, default=None)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--also-fps", type=float, default=0.0)
    ap.add_argument("--iters", type=int, default=500)
    ap.add_argument("--cleanup-iters", type=int, default=400)
    ap.add_argument("--smooth", type=float, default=1.0, help="IK weight on joint-angle acceleration (10 over-smooths "
                    "mocap: wrists kept 24%% of the source's jerk and missed their targets by 22 deg p95; 0.1 pops)")
    ap.add_argument("--twist", type=float, default=0.01, help="IK pull of the twist DOFs to neutral (skeleton.TWISTS); "
                    "0 lets humeral and forearm twist drift apart, 0.05+ pushes the palm's turn into wrist flexion")
    ap.add_argument("--no-fingers", action="store_true", help="keep the subject's canonical hands")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    body = MHRBody(a.subject / "mhr.npz", device=a.device)
    sk = load_source(a.source, fps_out=a.fps, t0=a.t0, dur=a.dur)
    m = solve_ik(body, sk, a.iters, w_smooth=a.smooth, w_twist=a.twist, fingers=not a.no_fingers)
    if a.cleanup_iters > 0:
        sol = contact_cleanup(body, m, iters=a.cleanup_iters)
    else:
        sol = {**m.save_fields(), "root_world": m.root_t}
    sol["source"] = str(a.source); sol["t0"] = a.t0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **sol)
    print(f"retarget_smplx: {len(sol['body_params'])} frames at {a.fps:g} fps -> {a.out}")
    if a.also_fps:
        o2 = a.out.with_name(a.out.stem + f"_{a.also_fps:g}.npz")
        np.savez(o2, **resample_motion(dict(sol), a.also_fps))
        print(f"  + {o2}")


if __name__ == "__main__":
    main()
