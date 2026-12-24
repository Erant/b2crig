"""A subject opened from its file alone (rigged.py): what comes back is what the rig had."""
from types import SimpleNamespace

import numpy as np
import pytest

from b2crig import rigged
from b2crig.face.rig import FaceRig, Layer
from b2crig.rig.hair import HairParams


def _face() -> FaceRig:
    r = np.random.default_rng(0)
    layer = lambda name, label, kind, source=None: Layer(name, r.normal(size=(3, 3)), np.array([[0, 1, 2]]), (label,), kind, source)
    own = [layer("face", 3, "skin", np.array([0, 2, 5])), layer("lip_lower", 4, "skin", np.array([1, 2, 3])),
           layer("lip_upper", 5, "skin", np.array([4, 5, 6])), layer("eye_r", 24, "eye", "r"), layer("eye_l", 25, "eye", "l"),
           layer("head", 26, "head"), *(layer(n, 27 + i, "mouth", r.random(3)) for i, n in enumerate(rigged.GF.JAW_LAYERS))]
    return FaceRig.of_layers(own, None, [], offset=r.normal(size=(8, 3)), landmarks=r.normal(size=(478, 3)),
                             seam=r.normal(size=(11, 3)), upper=np.arange(8) > 3, region=np.arange(8) % 2 == 0, chin=np.array([6, 1]),
                             eye_centre={"r": np.ones(3), "l": np.zeros(3)}, eye_radius={"r": 0.01, "l": 0.012})


def test_a_face_rig_survives_its_section():
    face, marks = _face(), np.random.default_rng(1).normal(size=(478, 3))
    f = rigged.face_section(face, marks, 0.9)
    cage = {L.name: {"V": L.verts, "F": L.faces, "classes": L.classes, **({"bi": L.source} if L.kind == "skin" else {"joint": 113})}
            for L in face.own}
    got = rigged._face_rig(f, cage, SimpleNamespace(verts_canon=np.zeros((8, 3))), [])
    for k in ("offset", "landmarks", "seam", "upper", "region", "chin"):
        assert np.array_equal(getattr(got, k), getattr(face, k)), k
    assert got.eye_radius == face.eye_radius and f.blink == 0.9 and f.landmarks_body is marks
    for a, b in zip(got.own, face.own, strict=True):
        assert (a.name, a.kind, a.classes) == (b.name, b.kind, b.classes) and np.array_equal(a.verts, b.verts)
        assert np.array_equal(a.source, b.source) if isinstance(b.source, np.ndarray) else a.source == b.source


def test_the_hair_shell_keeps_every_setting():
    shell = {"name": "hair", "rigid_joint": 113, "theta": np.zeros(3), "r": np.ones(3), "hair_params": {"smooth": 15}}
    got = rigged.hair_section([{"name": "upper", "bi": 0}, shell])
    assert HairParams(**got.params) == HairParams(smooth=15) and got.params["damping"] == HairParams().damping
    assert rigged.hair_section([{"name": "hair", "bi": 0}]) is None


def test_the_body_faces_of_the_file_are_found_again():
    faces = np.arange(30).reshape(-1, 3)
    keep = np.arange(10) % 3 != 1
    assert np.array_equal(rigged._which(faces, faces[keep]), keep)
    with pytest.raises(rigged.NotAnimatable):
        rigged._which(faces, faces[keep][::-1])


@pytest.mark.parametrize("ext, layers, why", [
    ({}, [], "not rigged"),
    ({"B2CRIG_rig": {}}, ["body", "face", "lip_upper"], "before the file kept"),
])
def test_what_cannot_be_animated_says_why(tmp_path, monkeypatch, ext, layers, why):
    monkeypatch.setattr(rigged.b2cgltf, "load", lambda _: SimpleNamespace(extension=lambda k: ext.get(k)))
    monkeypatch.setattr(rigged, "_cage_layers", lambda _: {n: {} for n in layers})
    with pytest.raises(rigged.NotAnimatable, match=why):
        rigged.load(tmp_path / "s.glb", tmp_path / "w")
