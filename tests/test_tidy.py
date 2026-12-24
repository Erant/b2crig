"""Colours by tag, armpit bindings: the parts that need no subject."""
import numpy as np
import pytest

from b2crig.rig import armpit, light, recolour
from b2crig.rig.binding import on_faces


@pytest.fixture
def small_views(monkeypatch):
    monkeypatch.setattr(light, "WIDTH", 225)
    monkeypatch.setattr(light, "HEIGHT", 325)
    monkeypatch.setattr(light, "PER_ORBIT", 4)


def _cloud(X, colour, label, size=0.004, opacity=4.0):
    n = len(X)
    f = {k: X[:, i].astype(np.float32) for i, k in enumerate("xyz")}
    f |= {f"f_dc_{i}": ((np.broadcast_to(colour, (n, 3))[:, i] - 0.5) / 0.28209479).astype(np.float32) for i in range(3)}
    f |= {f"scale_{i}": np.full(n, np.log(size), np.float32) for i in range(3)}
    f |= {f"rot_{i}": np.full(n, float(i == 0), np.float32) for i in range(4)}
    return f | {"f_rest_0": np.zeros(n, np.float32), "opacity": np.full(n, opacity, np.float32),
                "seg_label": np.broadcast_to(label, n).astype(np.float32).copy(), "seg_conf": np.ones(n, np.float32)}


def _join(*fs):
    return {k: np.concatenate([f[k] for f in fs]) for k in fs[0]}


def _tube(radius, n, seed):
    r = np.random.default_rng(seed)
    a, y = r.uniform(0, 2 * np.pi, n), r.uniform(0, 1.7, n)
    return np.c_[radius * np.cos(a), y, radius * np.sin(a)]


def test_seen_light_tells_the_shell_from_what_it_hides(small_views):
    f = _join(_cloud(_tube(0.15, 40000, 0), [0.8, 0.4, 0.1], 23, size=0.006), _cloud(_tube(0.05, 2000, 1), [0.1, 0.9, 0.1], 23))
    share, colour, known = light.seen(f, np.full(42000, 23))
    middle = (f["y"] > 0.2) & (f["y"] < 1.5)
    assert np.median(share[:40000]) > 0.2 and np.percentile(share[40000:][middle[40000:]], 95) < 0.05
    assert known[:40000].mean() > 0.3 and np.abs(np.median(colour[:40000][known[:40000]], 0) - [0.8, 0.4, 0.1]).max() < 0.03


def test_a_strip_without_splats_is_no_trouble(small_views, monkeypatch):
    f = _cloud(np.array([[0, 0, 0], [0, 1.7, 0], [0.001, 1.7, 0]], float), 0.5, 23, size=1e-5)
    monkeypatch.setattr(light, "FRAGMENTS", 10)
    assert (light.seen(f) > 0).any()


def test_hidden_splats_take_the_colour_seen_on_their_tag(small_views):
    f = _join(_cloud(_tube(0.15, 40000, 0), [0.8, 0.4, 0.1], 23, size=0.006), _cloud(_tube(0.12, 2000, 1), [0.1, 0.9, 0.1], 23))
    out = recolour.by_tag(f, lambda *a: None)
    rgb = 0.5 + 0.28209479 * np.stack([out[f"f_dc_{i}"] for i in range(3)], 1)
    hidden = np.arange(40000, 42000)[(f["y"][40000:] > 0.2) & (f["y"][40000:] < 1.5)]
    assert np.abs(np.median(rgb[hidden], 0) - [0.8, 0.4, 0.1]).max() < 0.05
    assert np.abs(rgb[:40000] - [0.8, 0.4, 0.1]).max() < 0.05   # what was right stays


def test_crumbs_go_and_hanging_things_stay():
    body = _tube(0.15, 5000, 0)
    r = np.random.default_rng(2)
    lump = lambda x: r.normal([x, 1.0, 0], 0.001, (20, 3))
    f = _join(_cloud(body, 0.5, 23), _cloud(lump(0.4), 0.5, 23))
    assert len(recolour.crumbs(f, body, lambda *a: None)["x"]) == 5000


def test_on_faces_rebuilds_the_point():
    r = np.random.default_rng(1)
    T, P = r.normal(size=(500, 3, 3)), r.normal(size=(500, 3)) * 2
    b, o = on_faces(P, T)
    u, w = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    n = np.cross(u, w)
    size = np.sqrt(np.linalg.norm(n, axis=1))[:, None]
    e1, n = u / np.linalg.norm(u, axis=1)[:, None], n / np.linalg.norm(n, axis=1)[:, None]
    foot = T[:, 0] + u * b[:, :1] + w * b[:, 1:]
    back = foot + size * (e1 * o[:, :1] + np.cross(n, e1) * o[:, 1:2] + n * o[:, 2:])
    assert np.abs(back - P).max() < 1e-9 and (b >= -1e-12).all() and (b.sum(1) <= 1 + 1e-12).all()
    grid = np.stack(np.meshgrid(np.linspace(0, 1, 21), np.linspace(0, 1, 21)), -1).reshape(-1, 2)
    grid = grid[grid.sum(1) <= 1]
    every = T[:, None, 0] + grid[None, :, :1] * u[:, None] + grid[None, :, 1:] * w[:, None]
    assert (np.linalg.norm(P - foot, axis=1) <= np.linalg.norm(P[:, None] - every, axis=2).min(1) + 1e-9).all()


def test_rebind_moves_wrong_and_stretched_splats_to_a_calm_face_of_their_side():
    faces = armpit._Faces(index=np.array([10, 11, 12, 13]), centre=np.array([[0, 0, 0], [0.02, 0, 0], [0.05, 0, 0], [0.5, 0, 0]], float),
                          arm=np.array([0.0, 0.5, 1.0, 1.0]), calm=np.array([True, False, True, True]), garment=np.zeros(4, bool))
    X = np.array([[0.04, 0, 0], [0.01, 0, 0], [0.02, 0, 0], [0.05, 0, 0]], float)
    on_arm, current = np.array([False, False, True, True]), np.array([2, 0, 1, -1])
    out = armpit._rebind(X, on_arm, np.zeros(4, bool), current, np.ones(4, bool), np.ones(4, bool), faces)
    assert list(out) == [10, -1, 12, -1]   # wrong side; right already; stretched; not on these layers


def test_random_walk_follows_alike_neighbours():
    # two parallel strips 6 mm apart, only their far ends known
    s = np.linspace(0, 0.1, 400)
    X = np.concatenate([np.c_[s, 0 * s, 0 * s], np.c_[s, 0 * s + 0.006, 0 * s]])
    z = object.__new__(armpit._Zone)
    z.X, z.colour, z.lean, z.zone = X, np.repeat([[0.9, 0.5, 0.1], [0.1, 0.1, 0.4]], 400, 0), np.zeros(800), np.ones(800, bool)
    z.is_arm, z.is_trunk = np.zeros(800, bool), np.zeros(800, bool)
    z.is_arm[:20], z.is_trunk[-20:] = True, True
    k, on = z.decide()
    assert on[:400].all() and not on[400:].any()


def test_joint_chain():
    assert armpit._below(np.array([-1, 0, 1, 1, 0, 4]), 1) == [1, 2, 3]
