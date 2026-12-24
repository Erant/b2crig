"""The face rig: MHR's face registered to the splat, split at the lips, with eyeballs and a generic mouth interior.

`FaceRig.build` registers and is saved to rig.npz; `layers` / `pose` give the cage in b2ctrain's terms. The cage is the
subject's usual one (body, garments, hair) with its face layer replaced by:

    face                  the registered face, without the lips; splats of the face and lids
    lip_lower, lip_upper  the two lips, no triangle across the seam
    eye_r, eye_l          front caps of the eyeballs: head + gaze
    head                  rigid with the head: splats deep behind the skin
    mouth_lower           lower teeth, gum and tongue: rigid with the jaw
    mouth_upper           upper teeth and gum: rigid with the head
    socket                the mouth's lining: its rim follows the lips
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator, RBFInterpolator, RegularGridInterpolator
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .. import b2ctrain as B
from ..cameras import Intrinsics, circular_orbit
from ..rig import layered, lbs
from ..rig.mhr import MHRBody, Posed
from . import anatomy as A
from . import geometry as G
from . import splats as S
from .workspace import FaceDir, pose_expressions, render

MAX_LANDMARK_ERR_PX = 8
MOUTH_ELLIPSE = np.array([0.036, 0.022])   # half axes of the reseeded lip zone, metres
MOUTH_ELLIPSE_DROP = 0.001                 # its centre sits this far under the seam
EYE_CAP_RADIUS = 0.0125                    # until the seeds measure it (seeds.fit_eyeball)
LIP_CLEARANCE = 0.0025                     # teeth and gums stay this far behind the posed lips, metres
LIP_SLOPE = 0.45                            # of the field that keeps them there
LIP_SHARE = 0.7                             # of it taken by the lips
HULL_AZIMUTHS = (-75, -60, -50, -40, -30, -20, 20, 30, 40, 50, 60, 75)
HULL_LENS = Intrinsics(1000, 1200, 2400.0, 2400.0, 500.0, 600.0)

CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)


@dataclass
class MouthPart:
    verts: np.ndarray
    faces: np.ndarray
    jaw: np.ndarray    # per vertex: 1 moves with the jaw, 0 with the head


@dataclass
class Layer:
    name: str
    verts: np.ndarray
    faces: np.ndarray
    classes: tuple
    kind: str                         # skin | eye | head | mouth
    source: object = None             # skin: body vertex of each vertex; eye: side; mouth: jaw weights


@dataclass
class FaceRig:
    offset: np.ndarray                # [V, 3] registration: MHR canonical vertex -> splat
    landmarks: np.ndarray             # [478, 3] on the splat
    seam: np.ndarray                  # [K, 3] the line between the lips, sorted by x
    upper: np.ndarray                 # [V] above the seam
    region: np.ndarray                # [V] around the mouth, facing forward
    web: np.ndarray                   # [F] body faces that span the closed lips
    eye_verts: np.ndarray             # [V] MHR's own eyeballs
    chin: np.ndarray                  # vertex indices rigid with the jaw
    blink_travel: np.ndarray          # [V] metres each vertex moves in a blink
    eye_centre: dict                  # side -> [3]
    parts: dict                       # name -> MouthPart
    eye_radius: dict = field(default_factory=lambda: dict.fromkeys(A.SIDES, EYE_CAP_RADIUS))
    body: MHRBody = None
    base: list = None                 # the subject's other cage layers

    # --- files ---
    ARRAYS = ("offset", "landmarks", "seam", "upper", "region", "web", "eye_verts", "chin", "blink_travel")

    def save(self, path: Path) -> None:
        out = {k: getattr(self, k) for k in self.ARRAYS}
        out |= {f"eye_centre_{s}": self.eye_centre[s] for s in A.SIDES} | {f"eye_radius_{s}": self.eye_radius[s] for s in A.SIDES}
        for n, p in self.parts.items():
            out |= {f"part_{n}_verts": p.verts, f"part_{n}_faces": p.faces, f"part_{n}_jaw": p.jaw}
        np.savez(path, part_names=list(self.parts), **out)

    @classmethod
    def load(cls, d: FaceDir, body: MHRBody) -> "FaceRig":
        z = np.load(d.rig)
        return cls(**{k: z[k] for k in cls.ARRAYS}, eye_centre={s: z[f"eye_centre_{s}"] for s in A.SIDES},
                   eye_radius={s: float(z[f"eye_radius_{s}"]) for s in A.SIDES},
                   parts={str(n): MouthPart(*(z[f"part_{n}_{k}"] for k in ("verts", "faces", "jaw"))) for n in z["part_names"]},
                   ).attach(d, body)

    @classmethod
    def of_subject(cls, subject: Path, body: MHRBody) -> "FaceRig | None":
        """The rig in <subject>/face, if the subject's face was rigged (build.build)."""
        root = Path(subject) / "face"
        return cls.load(FaceDir.open(root), body) if (root / "rig.npz").exists() else None

    @classmethod
    def of_layers(cls, own: list, body: MHRBody, base: list, **measures) -> "FaceRig":
        """A rig opened from a subject file (b2crig/rigged.py): it poses and tracks. What only building a face takes
        (web, eye_verts, blink_travel, parts) is not in the file."""
        rig = cls(**measures, web=None, eye_verts=None, blink_travel=None, parts={}, body=body, base=base)
        rig._own = own
        return rig

    def attach(self, d: FaceDir, body: MHRBody) -> "FaceRig":
        self.body = body
        layers = {L["name"]: L for L in layered.load_layers(d.subject)}
        if "face" not in layers:
            raise RuntimeError(f"{d.subject} has no face cage layer: run tools/build_layers.py on it")
        self._face_layer = layers.pop("face")
        self.base = list(layers.values())
        self._own = None
        return self

    # --- build ---
    @classmethod
    def build(cls, d: FaceDir, body: MHRBody, log=print) -> "FaceRig":
        V, F = body.verts_canon.astype(float), body.faces.astype(int)
        lm = np.load(d.landmarks)
        offset = _registration(V, lm, log)
        landmarks = lm["splat"].copy()
        travel = [np.linalg.norm(p - V, axis=1) for p in pose_expressions(
            body, [{A.JAW: 0.5}, dict.fromkeys(A.BLINK, 0.95)]).verts.cpu().numpy()]
        centre_line = (landmarks[A.INNER_LIP_UPPER] + landmarks[A.INNER_LIP_LOWER]) / 2
        seam = centre_line[np.argsort(centre_line[:, 0])]
        names = [str(n) for n in body.mhr.character_torch.skeleton.joint_names]
        eye_centre = {}
        for s in A.SIDES:
            near = cKDTree(V + offset).query(landmarks[A.EYE_CONTOUR[s]])[1]
            eye_centre[s] = body.joints_canon[names.index(f"{s}_eye")].astype(float) + offset[near].mean(0)
        parts = _mouth_parts(V + offset, F, landmarks, log)

        VR = V + offset
        mid = seam[len(seam) // 2]
        upper, web = _split_lips(VR, F, seam, travel[0])
        region = (np.linalg.norm(VR - mid, axis=1) < 0.045) & (G.vertex_normals(VR, F)[:, 2] > -0.5)
        eye_verts = np.zeros(len(V), bool)
        for s in A.SIDES:
            p = landmarks[A.EYE_CONTOUR[s]]
            eye_verts |= G.in_polygon(VR[:, :2], p[:, :2]) & (np.abs(VR[:, 2] - p[:, 2].mean()) < 0.03) & (travel[1] < 0.0015)
        offset = offset + _snap_lid_rims(VR, F, eye_verts, landmarks)
        shift, landmarks, seam = _inside_silhouette(d, V + offset, F, eye_verts, landmarks, seam, log)
        chin = np.nonzero((travel[0] > 0.8 * travel[0].max()) & (V[:, 1] < V[A.SEAM_LOWER_VERTEX, 1] - 0.018))[0]
        rig = cls(offset=offset + shift, landmarks=landmarks, seam=seam, upper=upper, region=region, web=web,
                  eye_verts=eye_verts, chin=chin, blink_travel=travel[1], eye_centre=eye_centre, parts=parts).attach(d, body)
        rig._settle_on_skin(S.load(d.splat), log)
        return rig

    def _settle_on_skin(self, f: dict, log=print) -> None:
        """Moves the mesh's front back to where the splat is seen to be, mouth and eyes left alone. Landmarks place the
        cheeks poorly: the mesh floats up to 14 mm in front of them, so the skin there passed for the inside of the head
        and stayed behind when the face moved."""
        mid, V = self.mouth_centre, self.verts
        n = G.vertex_normals(V, self.faces)
        t = _depth_error(f, next(L for L in self.own if L.name == "face"), mid)(V[:, [1, 0]])
        t *= np.clip((n[:, 2] - 0.1) / 0.3, 0, 1) * np.clip((V[:, 2] - (mid[2] - 0.075)) / 0.02, 0, 1)
        t *= G.smoothstep(np.clip((np.sqrt(self.mouth_ellipse(V)) - 1) / 0.6, 0, 1))
        t *= G.smoothstep(np.clip((np.minimum(*(self.eye_distance(V, s) for s in A.SIDES)) - 0.012) / 0.010, 0, 1))
        moved = t > 5e-4
        if moved.any():
            log(f"rig: {int(moved.sum())} vertices moved back onto the skin, mm p50 / max {np.median(t[moved]) * 1e3:.1f} / {t.max() * 1e3:.1f}")
        self.offset = self.offset.copy()
        self.offset[:, 2] -= t
        self._own = None

    # --- measures on it ---
    @property
    def verts(self) -> np.ndarray:
        """[V, 3] the registered canonical body."""
        return self.body.verts_canon.astype(float) + self.offset

    @property
    def faces(self) -> np.ndarray:
        return self.body.faces.astype(int)

    @property
    def mouth_centre(self) -> np.ndarray:
        return self.seam[len(self.seam) // 2]

    @property
    def corners(self) -> tuple[float, float]:
        """x of the mouth's corners."""
        return self.seam[0, 0], self.seam[-1, 0]

    @property
    def head_joint(self) -> int:
        return [str(n) for n in self.body.mhr.character_torch.skeleton.joint_names].index("c_head")

    def seam_y(self, x):
        return np.interp(x, self.seam[:, 0], self.seam[:, 1])

    def seam_z(self, x):
        return np.interp(x, self.seam[:, 0], self.seam[:, 2])

    def mouth_ellipse(self, P: np.ndarray, k: float = 1.0) -> np.ndarray:
        """< 1 inside the lip zone, scaled by k."""
        q = (P[:, :2] - self.mouth_centre[:2] + [0, MOUTH_ELLIPSE_DROP]) / (MOUTH_ELLIPSE * k)
        return (q ** 2).sum(1)

    def eye_contour(self, side: str) -> np.ndarray:
        return self.landmarks[A.EYE_CONTOUR[side]]

    def eye_distance(self, P: np.ndarray, side: str) -> np.ndarray:
        """Signed distance in the frontal plane to the eye's contour, negative inside."""
        c = self.eye_contour(side)[:, :2]
        d = G.nearest_on_polygon(P[:, :2], c)[2]
        return np.where(G.in_polygon(P[:, :2], c), -d, d)

    def skin_depth(self, X: np.ndarray, centre: np.ndarray, radius: float, k: int, eps: float,
                   exclude: np.ndarray | None = None) -> np.ndarray:
        """How far behind the registered front skin (along z, metres) each point lies."""
        V = self.verts
        front = (np.linalg.norm(V - centre, axis=1) < radius) & (G.vertex_normals(V, self.faces)[:, 2] > 0.1)
        return _surface_z(V[front if exclude is None else front & ~exclude], X, k, eps) - X[:, 2]

    # --- cage ---
    @property
    def own(self) -> list[Layer]:
        if self._own is None:
            self._own = self._make_layers()
        return self._own

    def set_eye_radius(self, side: str, radius: float) -> None:
        self.eye_radius[side] = float(radius)
        self._own = None

    def _make_layers(self) -> list[Layer]:
        V, F = self.verts, self.faces
        on_cage, moved = np.zeros(len(V), bool), np.abs(self.offset).sum(1) > 1e-5
        bi = self._face_layer["bi"]
        on_cage[bi] = True
        P = V.copy()               # where nothing was registered, the subject's own face layer
        raw = np.zeros_like(V)
        raw[bi] = self._face_layer["V"]
        P[on_cage & ~moved] = raw[on_cage & ~moved]
        skin = (on_cage | moved)[F].all(1) & ~self.web & ~self.eye_verts[F].any(1)
        lips, upper = skin & self.region[F].any(1), self.upper[F].sum(1) >= 2
        out = []
        for name, keep, classes in (("face", skin, (A.FACE, A.LID)), ("lip_lower", lips & ~upper, (A.LIP_LOWER,)),
                                    ("lip_upper", lips & upper, (A.LIP_UPPER,))):
            u, f = G.submesh(len(V), F, keep)
            out.append(Layer(name, P[u], f, classes, "skin", u))
        for s in A.SIDES:
            out.append(Layer(f"eye_{s}", *G.front_cap(self.eye_centre[s], self.eye_radius[s]), (A.EYE_LABEL[s],), "eye", s))
        head = self.body.joints_canon[self.head_joint].astype(float) + [0, 0.06, 0.02]
        out.append(Layer("head", *G.front_cap(head, 0.04), (A.HEAD_RIGID,), "head"))
        for name, parts, label in (("mouth_lower", ("teeth_lower", "gum_lower"), A.MOUTH_LOWER),
                                   ("mouth_upper", ("teeth_upper", "gum_upper"), A.MOUTH_UPPER),
                                   ("socket", ("socket",), A.SOCKET)):
            ps = [self.parts[p] for p in parts]
            first = np.cumsum([0] + [len(p.verts) for p in ps])
            out.append(Layer(name, np.concatenate([p.verts for p in ps]),
                             np.concatenate([p.faces + o for p, o in zip(ps, first)]), (label,), "mouth",
                             np.concatenate([p.jaw for p in ps])))
        return out

    def layers(self) -> list[B.CageLayer]:
        owned = {c for L in self.base for c in L["classes"]} | {c for L in self.own for c in L.classes}
        stable = self.body.faces[layered.stable_faces(self.body)]
        return [B.CageLayer("body", self.body.verts_canon, stable, [c for c in range(A.N_LABELS) if c not in owned]),
                *layered.cage_layers(self.body, self.base)[1:],
                *(B.CageLayer(L.name, L.verts.astype(np.float32), L.faces, L.classes) for L in self.own)]

    def layer_slices(self) -> dict[str, slice]:
        """Where each own layer's vertices sit in `pose`'s output."""
        n = len(self.body.verts_canon) + sum(len(L["V"]) for L in self.base)
        out = {}
        for L in self.own:
            out[L.name] = slice(n, n + len(L.verts))
            n += len(L.verts)
        return out

    def pose(self, posed: Posed, gaze: np.ndarray | None = None, hair_fps: float | None = None) -> np.ndarray:
        """[T, V, 3] cage vertices for `layers()`. `gaze` [T, 2]: yaw, pitch in degrees. `hair_fps`: `posed` is a whole
        clip at this rate, and the hair shell, if the subject has one (tools/build_hair.py), swings instead of
        staying rigid with the head."""
        parts = [layered.pose_layers(self.body, posed, self.base).cpu().numpy()]
        if hair_fps:
            clip = lambda a, b: Posed(verts=posed.verts[a:b], joints=posed.joints[a:b], rots=posed.rots[a:b])
            parts[0] = layered.hair_dynamics(self.body, None, None, None, parts[0], self.base, hair_fps, pose_fn=clip)
        Rr, tr = (x.cpu().numpy().astype(float) for x in lbs.relative_transforms(posed, self.body.pose()))
        verts = posed.verts.cpu().numpy().astype(float)
        Rh, th = Rr[:, self.head_joint], tr[:, self.head_joint]
        with_head = lambda V: np.einsum("tij,vj->tvi", Rh, V) + th[:, None]
        jaw = self._jaw_transforms(verts, Rh)
        for L in self.own:
            if L.kind == "skin":     # the body vertex, plus its registration offset turned with the skin
                idx, w = (x[L.source].cpu().numpy() for x in self.body._topk)
                R = np.einsum("vk,tvkij->tvij", w, Rr[:, idx])
                p = verts[:, L.source] + np.einsum("tvij,vj->tvi", R, L.verts - self.body.verts_canon[L.source])
                parts.append(p)
                if L.name == "face":     # lips included
                    skin = p, L.faces[np.linalg.norm(L.verts[L.faces].mean(1) - self.mouth_centre, axis=1) < 0.045]
            elif L.kind == "eye":
                g = np.zeros((len(verts), 2)) if gaze is None else np.asarray(gaze, float)
                R = Rotation.from_euler("yx", np.stack([g[:, 0], -g[:, 1]], 1), degrees=True).as_matrix()
                c = self.eye_centre[L.source]
                v = c + np.einsum("tij,vj->tvi", R, L.verts - c)
                parts.append(np.einsum("tij,tvj->tvi", Rh, v) + th[:, None])
            elif L.kind == "head":
                parts.append(with_head(L.verts))
            else:
                head = with_head(L.verts)
                p = head + L.source[None, :, None] * (np.stack([L.verts @ R.T + t for R, t in jaw]) - head)
                if L.name == "socket":
                    p = self._rim_to_lips(L, p, head, verts, Rh, th)
                parts.append(p)
        self._teeth_behind_skin(parts, *skin, Rh, th)
        return np.concatenate(parts, 1).astype(np.float32)

    def _teeth_behind_skin(self, parts, skin, F, Rh, th) -> None:
        """Keeps teeth and gums LIP_CLEARANCE behind the posed lips and the skin around them: a wide smile with a closed
        jaw draws the lower lip in and up over the upper teeth, by up to a centimetre. The lips give way forward by
        LIP_SHARE of what is missing, teeth and gums back by the rest. Only depth in the head's frame changes, by a field
        with a gentle slope (LIP_SLOPE): from the front everything stays where it is."""
        step, half = 0.0005, np.array([0.045, 0.035])
        size, first = np.ceil(2 * half / step).astype(int), len(parts) - len(self.own)
        at = [first + i for i, L in enumerate(self.own) if L.name in ("mouth_lower", "mouth_upper")]
        on_skin = [first + i for i, L in enumerate(self.own) if L.kind == "skin"]
        k = np.array([(i, j) for i in range(8) for j in range(8 - i)]) / 7
        bary = np.c_[k, 1 - k.sum(1)]
        for t in range(len(Rh)):
            local = lambda P: (P - th[t]) @ Rh[t]
            cell = lambda P: np.rint((P[:, :2] - self.mouth_centre[:2] + half) / step).astype(int)
            inside = lambda c: ((c >= 0) & (c < size)).all(1)
            lip = np.full(size, -np.inf)
            Q = np.einsum("sk,fkj->fsj", bary, local(skin[t])[F]).reshape(-1, 3)
            c = cell(Q)
            ok = inside(c)
            np.maximum.at(lip, tuple(c[ok].T), Q[ok, 2])
            lip = np.where(np.isfinite(lip), lip, maximum_filter(lip, 5))   # cells between the samples
            teeth = [local(parts[i][t]) for i in at]
            cells = [cell(P) for P in teeth]
            back = np.zeros(size)
            for P, c in zip(teeth, cells):
                ok = inside(c)
                np.maximum.at(back, tuple(c[ok].T), P[ok, 2] + LIP_CLEARANCE - lip[tuple(c[ok].T)] if ok.any() else 0)
            back[~np.isfinite(back)] = 0
            for _ in range(int(np.ceil(back.max() / (LIP_SLOPE * step)))):
                back = np.maximum(back, maximum_filter(back, footprint=CROSS) - LIP_SLOPE * step)
            if back.max() == 0:
                continue
            back = gaussian_filter(back, 1.0)
            for i, P, c in zip(at, teeth, cells):
                ok = inside(c)
                parts[i][t][ok] -= (1 - LIP_SHARE) * back[tuple(c[ok].T)][:, None] * Rh[t][:, 2]
            for i in on_skin:
                P = local(parts[i][t])
                c = cell(P)
                k = np.nonzero(inside(c) & (P[:, 2] > self.mouth_centre[2] - 0.045))[0]
                parts[i][t][k] += LIP_SHARE * back[tuple(c[k].T)][:, None] * Rh[t][:, 2]

    def _jaw_transforms(self, verts, Rh):
        """The rigid motion of the chin per frame: what the lower teeth follow."""
        chin = self.verts[self.chin]
        return [G.rigid(chin, v[self.chin] + self.offset[self.chin] @ R.T) for v, R in zip(verts, Rh)]

    def _rim_to_lips(self, L, p, head, verts, Rh, th):
        """The socket's rim (within 4 mm of the lips, fading over 14 more) carried by the lips' own motion."""
        V = self.verts
        (x0, x1), v = self.corners, L.verts
        line = np.nonzero(self.region & (np.abs(V[:, 1] - self.seam_y(V[:, 0])) < 0.004) & (V[:, 0] > x0) & (V[:, 0] < x1))[0]
        delta = verts + np.einsum("tij,vj->tvi", Rh, self.offset) - (np.einsum("tij,vj->tvi", Rh, V) + th[:, None])
        lip = {}
        for up in (True, False):
            g = line[self.upper[line] == up]
            d, i = cKDTree(V[g]).query(v, k=4)
            w = 1 / (d + 1e-3)
            lip[up] = np.einsum("vk,tvkj->tvj", w / w.sum(1, keepdims=True), delta[:, g[i]])
        jaw = L.source[None, :, None]
        rim = np.clip(1 - (self.seam_z(v[:, 0]) - v[:, 2] - 0.004) / 0.014, 0, 1)[None, :, None]
        return p + rim * (head + lip[True] * (1 - jaw) + lip[False] * jaw - p)


# --- the steps of FaceRig.build ---
def _depth_error(f: dict, face: "Layer", mid: np.ndarray, step: float = 0.002) -> RegularGridInterpolator:
    """(y, x) -> metres the face layer lies in front of the splat's visible surface, smoothed; 0 where unclear."""
    X, C, o = S.moments(f)
    near = (o > 0.01) & (np.abs(X[:, 0] - mid[0]) < 0.13) & (np.abs(X[:, 1] - mid[1]) < 0.14) & (X[:, 2] > mid[2] - 0.12)
    X, C, o = X[near], C[near], o[near]
    front = np.argsort(-X[:, 2])
    X, C, o = X[front], C[front], o[front]
    P = np.linalg.inv(C[:, :2, :2] + np.eye(2) * 1e-10)
    xs, ys = np.arange(-0.08, 0.0801, step) + mid[0], np.arange(-0.05, 0.0901, step) + mid[1]
    depth, cover = np.zeros((len(ys), len(xs))), np.zeros((len(ys), len(xs)))
    for i, y in enumerate(ys):   # straight-ahead rays through the splats, front to back
        e = np.c_[xs, np.full(len(xs), y)][:, None] - X[None, :, :2]
        alpha = o * np.exp(-0.5 * np.einsum("tni,nij,tnj->tn", e, P, e))
        w = np.cumprod(np.c_[np.ones(len(xs)), 1 - alpha], 1)[:, :-1] * alpha
        cover[i] = w.sum(1)
        depth[i] = (w * X[:, 2]).sum(1) / cover[i].clip(0.01)
    k = G.vertex_normals(face.verts, face.faces)[:, 2] > 0.15
    ahead = LinearNDInterpolator(face.verts[k][:, :2], face.verts[k][:, 2])(*np.meshgrid(xs, ys)) - depth
    ok = np.isfinite(ahead) & (cover > 0.7) & (ahead > -0.004) & (ahead < 0.018)
    total, share = gaussian_filter(np.where(ok, ahead, 0), 2.5), gaussian_filter(ok.astype(float), 2.5)
    ahead = np.where(share > 0.05, total / share.clip(0.05), 0) * np.clip(2 * share, 0, 1)
    return RegularGridInterpolator((ys, xs), ahead, bounds_error=False, fill_value=0.0)


def _surface_z(surface: np.ndarray, P: np.ndarray, k: int, eps: float) -> np.ndarray:
    d, i = cKDTree(surface[:, :2]).query(P[:, :2], k=k)
    w = 1 / (d + eps) ** 2
    return (surface[i][:, :, 2] * w).sum(1) / w.sum(1)


def _registration(V, lm, log) -> np.ndarray:
    """MHR's face to the splat's: rigid first (the body fit may hold the head off by centimetres), then a smooth local
    warp; both fade out away from the landmarks."""
    use = np.arange(A.N_MESH_LANDMARKS)
    use = use[(lm["splat_err"][use] < MAX_LANDMARK_ERR_PX) & (lm["mesh_err"][use] < MAX_LANDMARK_ERR_PX)]
    if len(use) < 100:
        raise RuntimeError(f"only {len(use)} of {A.N_MESH_LANDMARKS} landmarks agree between the views: cannot register the face")
    a, b = lm["mesh"][use], lm["splat"][use]
    R, t, residual = G.rigid_inliers(a, b, floor=0.006)
    to_splat = lambda X: X @ R.T + t
    shift = np.median(np.linalg.norm(to_splat(a) - a, axis=1))
    log(f"  head moved {1e3 * shift:.1f} mm onto the splat, landmarks {1e3 * np.median(residual):.1f} mm off before the warp")
    disp = b - to_splat(a)
    ok = np.linalg.norm(disp - np.median(disp, 0), axis=1) < 0.012
    fall = 0.03 + 1.5 * shift
    near = cKDTree(a[ok]).query(V)[0]
    k = near < 0.012 + fall
    warp = RBFInterpolator(a[ok], disp[ok], kernel="thin_plate_spline", smoothing=3e-5, degree=1, neighbors=80)(V[k])
    fade = lambda width: G.smoothstep(1 - (near[k] - 0.008) / width)[:, None]
    offset = np.zeros_like(V)
    offset[k] = (to_splat(V[k]) - V[k]) * fade(fall) + np.clip(warp, -0.012, 0.012) * fade(0.03)
    return offset


def _mouth_parts(VR, F, landmarks, log) -> dict[str, MouthPart]:
    """ICT-FaceKit's teeth, gums and socket, scaled onto the splat's landmarks and pushed back clear of the skin."""
    N, jaw_open, IF = A.load_ict()
    pairs = A.ICT_TO_MEDIAPIPE
    a = N[[A.ICT_LANDMARKS[k] for k in pairs]]
    b = landmarks[list(pairs.values())]
    w = np.array([6.0 if k >= A.ICT_FIRST_MOUTH_LANDMARK else 1.0 for k in pairs])
    R, t, s = G.rigid(a, b, w, scale=True)
    X = s * N @ R.T + t
    front = (np.linalg.norm(VR - landmarks[A.LIP_TOP], axis=1) < 0.07) & (G.vertex_normals(VR, F)[:, 2] > 0.1)
    teeth = X[A.ICT_TEETH_UPPER[0]:A.ICT_TEETH_LOWER[1]]
    clearance = np.quantile(_surface_z(VR[front], teeth, 5, 5e-4) - teeth[:, 2], 0.01)
    push = max(0.0, 0.005 - clearance)
    X[A.ICT_SOCKET[0]:A.ICT_TEETH_LOWER[1], 2] -= push
    X[slice(*A.ICT_TEETH_UPPER), 1] -= 0.0015
    log(f"  mouth interior: scale {s:.5f}, {1e3 * np.median(np.linalg.norm(s * a @ R.T + t - b, axis=1)):.1f} mm off the "
        f"landmarks, teeth pushed back {1e3 * push:.1f} mm")
    motion = np.linalg.norm(s * (jaw_open - N) @ R.T, axis=1)
    jaw = np.clip(motion / np.median(motion[slice(*A.ICT_TEETH_LOWER)]), 0, 1)
    within = lambda r: (IF >= r[0]).all(1) & (IF < r[1]).all(1)
    gums, lower = within(A.ICT_GUMS), jaw[IF].mean(1) >= 0.5
    out = {}
    for name, keep in (("teeth_upper", within(A.ICT_TEETH_UPPER)), ("teeth_lower", within(A.ICT_TEETH_LOWER)),
                       ("gum_upper", gums & ~lower), ("gum_lower", gums & lower), ("socket", within(A.ICT_SOCKET))):
        u, f = G.submesh(len(X), IF, keep)
        out[name] = MouthPart(X[u], f, np.ones(len(u)) if name == "teeth_lower" else jaw[u])
    return out


def _split_lips(VR, F, seam, jaw_travel) -> tuple[np.ndarray, np.ndarray]:
    """-> [V] above the seam, [F] faces that bridge the closed lips. At the seam itself the lips touch, so there the
    vertex's motion with the jaw decides, not its height."""
    x, y = VR[:, 0], np.interp(VR[:, 0], seam[:, 0], seam[:, 1])
    (x0, x1), mid = (seam[0, 0], seam[-1, 0]), seam[len(seam) // 2]
    upper = VR[:, 1] > y
    close = np.nonzero((x > x0 - 0.001) & (x < x1 + 0.001) & (np.abs(VR[:, 1] - y) < 0.006)
                       & (np.linalg.norm(VR - mid, axis=1) < 0.04))[0]
    for i, nb in zip(close, cKDTree(VR[close, :2]).query_ball_point(VR[close, :2], 0.006)):
        upper[i] = jaw_travel[i] < 0.5 * jaw_travel[close[nb]].max()
    m, c = upper[F], VR[F].mean(1)
    web = m.any(1) & ~m.all(1) & (c[:, 0] > x0) & (c[:, 0] < x1) & (np.linalg.norm(c - mid, axis=1) < 0.04)
    return upper, web


def _snap_lid_rims(VR, F, eye_verts, landmarks) -> np.ndarray:
    """[V, 3] moving the lids' margin (the ring around MHR's eyeball) onto the splat's eye contour."""
    rim = np.setdiff1d(np.unique(F[eye_verts[F].any(1)]), np.nonzero(eye_verts)[0])
    delta = np.zeros((len(rim), 3))
    for s in A.SIDES:
        p = landmarks[A.EYE_CONTOUR[s]]
        k = np.linalg.norm(VR[rim] - p.mean(0), axis=1) < 0.025
        delta[k, :2] = G.nearest_on_polygon(VR[rim][k][:, :2], p[:, :2])[0] - VR[rim][k][:, :2]
    d, i = cKDTree(VR[rim]).query(VR, k=6)
    w = np.exp(-(d / 0.003) ** 2)
    move = (w[:, :, None] * delta[i]).sum(1) / np.maximum(w.sum(1), 1e-9)[:, None] * np.exp(-(d[:, 0] / 0.004) ** 2)[:, None]
    move[eye_verts] = 0
    return move


class _Silhouettes:
    """The delivered splat's alpha from around the face: is a point outside its outline in any view?"""

    def __init__(self, d: FaceDir, target: np.ndarray):
        self.poses = [circular_orbit(target, 0.7, 0, 1, a, 0.0)[0] for a in HULL_AZIMUTHS]
        images = render(d.splat, d.work / "silhouette", HULL_LENS, self.poses, [f"v{i}" for i in range(len(self.poses))],
                        background=(0, 0, 0))
        self.solid = [im[:, :, 3] / 255.0 >= 0.5 for im in images]

    def outside(self, P: np.ndarray) -> np.ndarray:
        K, out = HULL_LENS, np.zeros(len(P), bool)
        for (R, p), solid in zip(self.poses, self.solid):
            q = (P - p) @ np.asarray(R)
            u = np.rint(K.cx + K.fx * q[:, 0] / -q[:, 2]).astype(int).clip(0, K.width - 1)
            v = np.rint(K.cy - K.fy * q[:, 1] / -q[:, 2]).astype(int).clip(0, K.height - 1)
            out |= ~solid[v, u]
        return out


def _inside_silhouette(d, V0, F, eye_verts, landmarks, seam, log, max_shift: float = 0.0035):
    """Pull the registered face inside the splat's own outline. One smooth displacement, applied to the landmarks and
    the seam too, so nothing that lies on the skin changes order. -> [V, 3] shift, landmarks, seam"""
    nose, chin = landmarks[A.NOSE_TIP], landmarks[A.CHIN]
    views, V, normals = _Silhouettes(d, nose), V0.copy(), G.vertex_normals(V0, F)
    k = np.nonzero((np.linalg.norm(V - nose, axis=1) < 0.095) & (normals[:, 2] > -0.2) & ~eye_verts
                   & (V[:, 1] < nose[1] + 0.075) & (V[:, 1] > chin[1] + 0.004))[0]
    before = views.outside(V[k]).sum()
    dist, near = cKDTree(V[k]).query(V, k=24)
    w, fade = np.exp(-0.5 * (dist / 0.005) ** 2), np.clip(1 - dist[:, 0] / 0.010, 0, 1) * ~eye_verts
    for _ in range(8):
        P, depth = V[k].copy(), np.zeros(len(k))
        for _ in range(12):
            out = views.outside(P)
            if not out.any():
                break
            P[out] -= normals[k][out] * 0.0005
            depth[out] += 0.0005
        if depth.max() == 0:
            break
        inward = (normals[k] * depth[:, None])[near]
        V -= (w[:, :, None] * inward).sum(1) / np.maximum(w.sum(1), 1e-9)[:, None] * fade[:, None]
    shift = V - V0
    shift *= np.minimum(1, max_shift / np.maximum(np.linalg.norm(shift, axis=1), 1e-9))[:, None]
    tree = cKDTree(V0[k])

    def carried(P):
        dd, i = tree.query(P, k=12)
        g = np.exp(-0.5 * (dd / 0.003) ** 2)
        return P + (shift[k][i] * g[:, :, None]).sum(1) / np.maximum(g.sum(1), 1e-9)[:, None]

    landmarks = landmarks.copy()
    ok = np.isfinite(landmarks).all(1) & (np.linalg.norm(landmarks - nose, axis=1) < 0.12)
    landmarks[ok] = carried(landmarks[ok])
    log(f"  outside the splat's outline: {before} -> {views.outside((V0 + shift)[k]).sum()} of {len(k)} vertices")
    return shift, landmarks, carried(seam)
