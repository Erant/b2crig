"""Which side of the closed armpit each splat belongs to, and a cage face on that side for it to follow.

b2ctrain binds a splat to the nearest face of its label's layer. In an A pose the arm and the flank nearly touch: a vest
follows the raised arm, a sleeve stays on the flank, and what sits on the faces between them is spread into a web. Here
the side comes from the tags, not from the nearest surface:

  * Sapiens2's arm tags are arm and its torso tag is torso. A garment is one tag (vest, shirt and sleeve are all Upper
    Clothing), so a garment splat is only certain where it is clearly nearer one side, and an arm only wears a sleeve
    where its outside, station by station, is mostly garment;
  * where sleeve and flank are seen to differ in colour, colour counts too, and neither side reaches further off the body
    than it is seen to;
  * the rest is decided by a random walk over neighbouring splats, which crosses easily between alike ones.

Splats on the wrong side, or on a face that stretches when the arms go up, get the nearest calm face of their own side.
The rest pose does not change: a splat bound to any face is where it was..
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import torch
from scipy.spatial import cKDTree

from .. import b2ctrain as B
from ..face import splats as S
from ..motion.procedural import HeldPoses
from . import layered, lbs
from .binding import nearest
from .crease import vertex_normals
from .mhr import MHRBody
from .skeleton import JOINT

ARM_TAGS = {"r": (14, 15, 16, 20), "l": (5, 6, 7, 11)}
GARMENT, TORSO = (1, 23), 22
RAISED = (0.7, 1.3, 1.9)          # rad the arms are lifted by to find the faces that stretch
MAX_STRETCH = 1.35
STATIONS = 18                     # along the upper arm, 0.1 of its length each, from 0.45 before the shoulder joint
MIN_SAMPLE = 200                  # splats to learn a palette from
MARGIN = 0.006                    # m added to the seen reach
MAX_MOVE = 0.08                   # m to the new face
NEIGHBOURS, NEAR, ALIKE = 16, 0.006, 0.12   # random walk: splats, m, RGB


@dataclass
class Sides:
    arm: np.ndarray      # [N] bool: moves with an arm
    loose: np.ndarray    # [N] bool: further from arm and torso than either is seen to reach
    face: np.ndarray     # [N] the cage face to follow instead of b2ctrain's own choice, -1 = keep that

    def take(self, k) -> "Sides":
        return Sides(self.arm[k], self.loose[k], self.face[k])


@dataclass
class _Faces:
    """The body's and the upper garment's cage faces."""
    index: np.ndarray    # into the whole cage
    centre: np.ndarray
    arm: np.ndarray      # share of arm in their skinning
    calm: np.ndarray     # do not stretch as the arms go up
    garment: np.ndarray


def sides(f: dict, body: MHRBody, layers: list[B.CageLayer], base: list[dict], log=print) -> Sides:
    """`layers`: the whole cage, its first ones the body and then `base` (layered.load_layers). `f` in the rest pose."""
    X, tag = S.xyz(f), np.rint(f["seg_label"]).astype(int)
    V, normals = body.verts_canon.astype(float), vertex_normals(body.verts_canon, body.faces)
    W = lbs.dense_weights(*body.skin, len(V), len(body.parents))
    weight = {s: W[:, _below(body.parents, JOINT[f"{s}_shoulder"])].sum(1) for s in "rl"}
    arm = np.maximum(weight["r"], weight["l"])
    trunk = np.flatnonzero((arm < 0.2) & (W[:, [JOINT[k] for k in ("pelvis", "spine0", "spine1", "spine2", "spine3")]].sum(1) > 0.5))
    faces = _faces(body, layers, base, arm)
    slot = np.full(sum(len(L.faces) for L in layers), -1)
    slot[faces.index] = np.arange(len(faces.index))
    bound = nearest(f, layers)[0]
    current = np.where(bound >= 0, slot[bound], -1)   # unbound, or bound to another layer: not ours
    garment = np.isin(tag, GARMENT)
    out = Sides(np.isin(tag, ARM_TAGS["r"] + ARM_TAGS["l"]) | (garment & (arm[cKDTree(V).query(X)[1]] > 0.5)),
                np.zeros(len(X), bool), np.full(len(X), -1))
    for s in "rl":
        shoulder, elbow = (body.joints_canon[JOINT[f"{s}_{k}"]] for k in ("shoulder", "elbow"))
        limb = np.flatnonzero(weight[s] > 0.6)
        zone = _Zone(f, X, tag, garment, V, normals, limb, trunk, shoulder, elbow, np.isin(tag, ARM_TAGS[s]))
        if not zone.usable:
            log(f"armpit: nothing to decide on side {s}")
            continue
        k, on_arm = zone.decide()
        out.arm[k], out.loose[zone.beyond] = on_arm, True
        out.face[k] = _rebind(X[k], on_arm, garment[k], current[k], zone.crease[k], zone.sleeve[k], faces)
        log(f"armpit: side {s}, {len(k)} splats, {int(on_arm.sum())} on the arm, {int((out.face[k] >= 0).sum())} rebound")
    return out


def _below(parents, joint: int) -> list[int]:
    """The joint and everything it carries (parents come before children)."""
    chain = {joint}
    for j, p in enumerate(np.asarray(parents)):
        if int(p) in chain:
            chain.add(j)
    return sorted(chain)


def _faces(body, layers, base, arm) -> _Faces:
    lift = HeldPoses("raised", poses=[{("r_shoulder", "y"): v, ("l_shoulder", "y"): v} for v in RAISED], trans_s=0)
    offsets = torch.as_tensor(lift.offsets(len(RAISED), 1.0), device=body.device)
    raised = layered.pose_layers(body, body.pose(body.body0.expand(len(RAISED), -1) + offsets), base).cpu().numpy()
    rest = np.concatenate([L.verts for L in layers]).astype(float)
    first_vert = np.cumsum([0] + [len(L.verts) for L in layers])
    first_face = np.cumsum([0] + [len(L.faces) for L in layers])
    parts = []
    for i, L in enumerate(layers):
        if L.name == "body":
            source = np.arange(len(arm))
        elif L.name == "upper":
            source = np.asarray(next(b["bi"] for b in base if b["name"] == "upper"))
        else:
            continue
        F = np.asarray(L.faces)
        length = lambda P: np.linalg.norm(P[F + first_vert[i]] - P[np.roll(F, -1, 1) + first_vert[i]], axis=2)
        at_rest = np.maximum(length(rest), 1e-6)
        stretch = np.max([length(p) / at_rest for p in raised], 0).max(1)
        parts.append(_Faces(np.arange(len(F)) + first_face[i], rest[F + first_vert[i]].mean(1), arm[source[F]].mean(1),
                            stretch < MAX_STRETCH, np.full(len(F), L.name == "upper")))
    return _Faces(*(np.concatenate([getattr(p, k) for p in parts]) for k in ("index", "centre", "arm", "calm", "garment")))


class _Zone:
    """The splats around one armpit and what is known of them."""

    def __init__(self, f, X, tag, garment, V, normals, limb, trunk, shoulder, elbow, skin):
        colour, visible = S.rgb(f), f["opacity"] > 0
        self.X, self.colour = X, colour
        to_arm, ia = cKDTree(V[limb]).query(X)
        to_trunk, it = cKDTree(V[trunk]).query(X)
        axis = elbow - shoulder
        along = (X - shoulder) @ axis / (axis @ axis)          # 0 at the shoulder joint, 1 at the elbow
        cloth = garment | (tag == TORSO)
        self.zone = (to_arm < 0.14) & (to_trunk < 0.16) & (along > -0.45) & (along < 1.3) & (cloth | skin)
        self.crease = (to_arm < 0.1) & (to_trunk < 0.1) & (along > 0.18)   # below the shoulder's own seam
        z = self.zone

        # a sleeve, by station: on the side of the arm away from the trunk
        outside = ((X - V[trunk[it]]) * normals[limb[ia]]).sum(1) > 0
        station = np.clip(((along + 0.45) / 0.1).astype(int), 0, STATIONS - 1)
        shown = z & outside & (to_arm < 0.05) & (to_trunk > 0.05)
        per = lambda m: np.bincount(station[m], minlength=STATIONS)
        self.sleeve = (per(shown & ~skin) / np.maximum(per(shown), 1))[station] > 0.5

        # how far off the body each side is seen to stand
        on_arm = z & visible & (to_trunk > to_arm + 0.04) & (along > 0.2) & (along < 1)
        on_trunk = cloth & visible & (to_arm > to_trunk + 0.05) & (to_trunk < 0.12) & (along > 0.1) & (along < 1.6)
        self.usable = on_arm.sum() >= MIN_SAMPLE and on_trunk.sum() >= MIN_SAMPLE
        if not self.usable:
            return
        arm_reach = np.percentile(to_arm[on_arm], 95) + MARGIN
        trunk_reach = np.percentile(to_trunk[on_trunk], 95) + MARGIN

        self.lean = np.zeros(len(X))   # log odds of the sleeve's colours over the trunk's, 0 where both wear the same
        a = garment & visible & z & (along > 0.35) & (to_trunk > to_arm + 0.04) & (to_arm < 0.05)
        b = garment & visible & (to_trunk < 0.05) & (to_arm > to_trunk + 0.05) & (along > 0.1) & (along < 1.6)
        if self.sleeve[a].any() and a.sum() > MIN_SAMPLE and b.sum() > MIN_SAMPLE:
            gap = lambda m: cKDTree(colour[m]).query(colour[z], k=20)[0][:, -1] + 0.02
            self.lean[z] = np.clip(3 * np.log(gap(b) / gap(a)) - np.log(a.sum() / b.sum()), -4, 4) * garment[z]

        self.is_arm = z & (skin | (self.sleeve & (to_trunk > to_arm + 0.03) & (to_trunk > 0.05) & (self.lean > -1.5)))
        self.is_trunk = z & ~self.is_arm & ((tag == TORSO) | ((to_arm > to_trunk + 0.03) & (self.lean < 1.5))
                                            | (~self.sleeve & (along > 0.1) & ~skin))
        off_arm = z & (to_arm > arm_reach) & (along > 0.1)
        self.is_arm &= ~off_arm
        self.is_trunk |= off_arm & (to_trunk < trunk_reach)
        self.beyond = off_arm & (to_trunk > trunk_reach)

    def decide(self) -> tuple[np.ndarray, np.ndarray]:
        """-> the zone's splats, [k] bool: on the arm"""
        k = np.flatnonzero(self.zone)
        X, colour, lean = self.X[k], self.colour[k], self.lean[k]
        d, j = cKDTree(X).query(X, k=NEIGHBOURS + 1)
        d, j = d[:, 1:], j[:, 1:]
        alike = np.linalg.norm(colour[:, None] - colour[j], axis=2)
        w = np.exp(-(d / NEAR) ** 2 - (alike / ALIKE) ** 2) + 1e-5
        A = sp.coo_matrix((w.ravel(), (np.repeat(np.arange(len(k)), NEIGHBOURS), j.ravel())), shape=(len(k),) * 2).tocsr()
        A = A + A.T
        L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
        p = np.where(self.is_arm[k], 1.0, 0.0)
        known = self.is_arm[k] | self.is_trunk[k]
        q, c = np.flatnonzero(~known), np.flatnonzero(known)
        if len(q) and len(c):
            pull = 0.15 * np.abs(lean[q])
            p[q], _ = sla.cg(L[q][:, q] + sp.diags(pull + 1e-9), pull * (lean[q] > 0) - L[q][:, c] @ p[c], rtol=1e-5, maxiter=3000)
        return k, p > 0.5


def _rebind(X, on_arm, garment, current, crease, sleeve, faces: _Faces) -> np.ndarray:
    """[k] the face (index into the whole cage) of the splats that need another one, else -1."""
    ours = current >= 0
    wrong = ours & ((faces.arm[current] > 0.5) != on_arm) & crease
    spread = ours & ~faces.calm[current] & (crease | ~sleeve)
    move, out = wrong | spread, np.full(len(X), -1)
    for side in (True, False):
        own = faces.calm & ((faces.arm > 0.5) == side)
        skin_faces, cloth_faces = np.flatnonzero(own & ~faces.garment), np.flatnonzero(own & faces.garment)
        for cloth in (True, False):
            m = np.flatnonzero(move & (on_arm == side) & (garment == cloth))
            if not len(m) or not len(skin_faces):
                continue
            d, j = cKDTree(faces.centre[skin_faces]).query(X[m])
            new = skin_faces[j]
            if cloth and len(cloth_faces):   # a garment keeps to the garment's layer when that has a face near
                e, i = cKDTree(faces.centre[cloth_faces]).query(X[m])
                new, d = np.where(e < d + 0.03, cloth_faces[i], new), np.minimum(d, e)
            near = d <= MAX_MOVE
            out[m[near]] = faces.index[new[near]]
    return out
