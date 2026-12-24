"""A rigged subject opened from its subject file alone, to be animated: no work directory, no training data.

    s = rigged.load(SUBJECT.glb, work)          the body, the cage layers and, if its face is rigged, the face rig
    export.gltf.clip(SUBJECT.glb, s, ...)

What the cage does not say comes from B2CRIG_face and B2CRIG_hair (b2cgltf SPEC 5.4, 5.5), which export/gltf.rig writes
with `face_section` and `hair_section`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

import b2cgltf
from b2cgltf.b2crig import face as GF
from b2cgltf.b2crig import rig as GR

from . import subject as SUB
from .face.rig import FaceRig, Layer
from .rig.hair import HairParams
from .rig.mhr import MHRBody

SKIN = ("face", "lip_lower", "lip_upper")


class NotAnimatable(ValueError):
    """The file does not hold what a new motion takes."""


@dataclass
class Rigged:
    body: MHRBody
    layers: list                             # as rig/layered.load_layers, without the face's own
    face: FaceRig | None = None
    mesh_landmarks: np.ndarray | None = None  # [478, 3] on the MHR body (face/track.py)
    blink: float | None = None


# --- writing ---
def face_section(face: FaceRig, mesh_landmarks: np.ndarray, blink: float) -> GF.Face:
    return GF.Face(offset=face.offset, landmarks=face.landmarks, landmarks_body=mesh_landmarks, seam=face.seam,
                   upper=np.flatnonzero(face.upper), region=np.flatnonzero(face.region), chin=face.chin,
                   eye_centre=face.eye_centre, eye_radius=face.eye_radius,
                   jaw={L.name: L.source for L in face.own if L.kind == "mouth"}, blink=blink)


def hair_section(layers: list) -> GF.Hair | None:
    """For the hair shell (rig/hair.py) among a subject's layers, if it has one."""
    for L in layers:
        if "rigid_joint" in L and "theta" in L:
            params = asdict(HairParams(**L.get("hair_params", {})))
            params.pop("extra")
            return GF.Hair(L["name"], L["theta"], L["r"], params)
    return None


# --- reading ---
def load(subject_glb: Path, work: Path, device: str = "cuda") -> Rigged:
    """`work` gets the body's mhr.npz."""
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    doc = b2cgltf.load(subject_glb)
    if doc.extension(GR.RIG) is None:
        raise NotAnimatable("this subject is not rigged")
    cage, shell, face = _cage_layers(doc), GF.read_hair(doc), GF.read_face(doc)
    if face is None and "lip_upper" in cage:
        raise NotAnimatable("this subject's face was rigged before the file kept its rig: rig it again, or add it from its "
                            "work directory with tools/export_gltf.py face")
    body = MHRBody(SUB.mhr_npz(subject_glb, work / "mhr.npz"), device=device)
    body._stable_faces = _which(body.faces, cage.pop("body")["F"])
    own = {n: cage.pop(n) for n in ([*SKIN, "eye_r", "eye_l", "head", *GF.JAW_LAYERS] if face is not None else ())}
    for n, L in cage.items():
        if shell is not None and n == shell.layer:
            L.update(rigid_joint=L.pop("joint"), theta=shell.theta, r=shell.radius, hair_params=shell.params)
        elif "bi" not in L:
            raise NotAnimatable(f"the file does not say how its cage layer {n} moves: rig the subject again")
    out = Rigged(body, list(cage.values()))
    if face is not None:
        out.face = _face_rig(face, own, body, out.layers)
        out.mesh_landmarks, out.blink = face.landmarks_body.astype(float), face.blink
    return out


def _cage_layers(doc) -> dict:
    rig = doc.extension(GR.RIG)
    prims = doc.json["meshes"][doc.json["nodes"][rig["cageNode"]]["mesh"]]["primitives"]
    out = {}
    for m, p in zip(rig["layers"], prims):
        at = p["attributes"]
        L = {"name": m["name"], "classes": tuple(m["classes"]), "V": doc.accessor(at["POSITION"]),
             "F": doc.accessor(p["indices"]).astype(np.int64).reshape(-1, 3)}
        if "_B2CRIG_BODY_INDEX" in at:
            L["bi"] = np.rint(doc.accessor(at["_B2CRIG_BODY_INDEX"])).astype(np.int64)
        elif m["name"] != "body":
            L["joint"] = int(doc.accessor(at["JOINTS_0"])[0, 0])
        out[m["name"]] = L
    return out


def _which(faces: np.ndarray, some: np.ndarray) -> np.ndarray:
    """[F] bool: the body faces that are in the file's body layer (rig/layered.stable_faces, as it was rigged)."""
    wanted = set(map(tuple, some.tolist()))
    mask = np.fromiter((tuple(f) in wanted for f in faces.tolist()), bool, len(faces))
    if not np.array_equal(faces[mask], some):
        raise NotAnimatable("the cage's body layer is not made of the body's own faces")
    return mask


def _face_rig(f: GF.Face, own: dict, body: MHRBody, base: list) -> FaceRig:
    def layer(name, L):
        kind = "skin" if name in SKIN else "eye" if name.startswith("eye_") else "head" if name == "head" else "mouth"
        source = {"skin": L.get("bi"), "eye": name[-1], "head": None, "mouth": f.jaw.get(name)}[kind]
        return Layer(name, L["V"].astype(float), L["F"], L["classes"], kind, source)

    def mask(index):
        m = np.zeros(len(body.verts_canon), bool)
        m[index] = True
        return m
    return FaceRig.of_layers([layer(n, L) for n, L in own.items()], body, base, offset=f.offset.astype(float),
                             landmarks=f.landmarks.astype(float), seam=f.seam.astype(float), upper=mask(f.upper),
                             region=mask(f.region), chin=f.chin, eye_centre=f.eye_centre, eye_radius=f.eye_radius)
