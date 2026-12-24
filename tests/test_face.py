"""b2crig/face: the numerics the face rig stands on (no GPU, no subject)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation

from b2crig.cameras import Intrinsics, circular_orbit
from b2crig.face import anatomy as A
from b2crig.face import budget, detect, evaluate, geometry as G, register, splats as S, track, workspace as W


def _splats(n=200, seed=0, spread=0.01):
    r = np.random.default_rng(seed)
    f = {k: r.normal(0, spread, n).astype(np.float32) for k in "xyz"}
    f |= {f"f_dc_{i}": r.normal(0, 1, n).astype(np.float32) for i in range(3)}
    f["f_rest_0"] = np.zeros(n, np.float32)
    f["opacity"] = r.normal(0, 1, n).astype(np.float32)
    f |= {f"scale_{i}": np.log(r.uniform(0.001, 0.004, n)).astype(np.float32) for i in range(3)}
    f |= {f"rot_{i}": q for i, q in enumerate(Rotation.random(n, random_state=seed).as_quat().astype(np.float32).T)}
    f["seg_label"] = np.full(n, 3, np.float32)
    return f


def test_rigid_recovers_rotation_translation_and_scale():
    r = np.random.default_rng(1)
    a, R, t = r.normal(size=(30, 3)), Rotation.random(random_state=2).as_matrix(), np.array([0.1, -0.4, 2.0])
    got = G.rigid(a, 1.7 * a @ R.T + t, r.uniform(0.5, 3, 30), scale=True)
    assert np.allclose(got[0], R) and np.allclose(got[1], t) and got[2] == pytest.approx(1.7)


def test_rigid_inliers_ignores_outliers():
    a = np.random.default_rng(1).normal(0, 0.05, (60, 3))
    b = a + [0.02, 0, 0]
    b[:8] += 0.05
    R, t, e = G.rigid_inliers(a, b, floor=0.001)
    assert np.allclose(R, np.eye(3), atol=1e-6) and np.allclose(t, [0.02, 0, 0], atol=1e-6) and (e[:8] > 0.05).all()


def test_polygon_distance_and_side():
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1.0]])
    Q = np.array([[0.5, 0.9], [0.5, 1.2], [2.0, 0.5]])
    P, N, d = G.nearest_on_polygon(Q, square)
    assert G.in_polygon(Q, square).tolist() == [True, False, False]
    assert np.allclose(d, [0.1, 0.2, 1.0]) and np.allclose(P[2], [1, 0.5]) and np.allclose(N, [[0, 1], [0, 1], [1, 0]])
    assert np.allclose(G.nearest_on_polygon(Q, square[::-1])[1], N)   # outward for either winding


def test_surface_samples_lie_on_it_at_the_asked_density():
    V, F = G.front_cap(np.zeros(3), 0.012)
    P, fi, bary = G.sample_surface(V, F, G.face_areas(V, F), 0.0005)
    assert len(P) == pytest.approx(G.face_areas(V, F).sum() / 0.0005 ** 2, abs=2)
    assert np.allclose(bary.sum(1), 1) and bary.min() >= 0
    assert np.allclose(np.einsum("nk,nkj->nj", bary, V[F[fi]]), P)
    assert len(G.sample_surface(V, F, np.zeros(len(F)), 0.0005)[0]) == 0


def test_truncated_moments_match_samples():
    r = np.random.default_rng(3)
    L = r.normal(size=(3, 3)) * 0.01
    C, X, P = (L @ L.T)[None], np.array([[0.01, 0.02, 0.0]]), np.array([[0.012, 0.018, 0.001]])
    N = G.normalized(r.normal(size=(1, 3)))
    Xc, Cc, _, mass = S.truncate(X, C, np.array([0.7]), P, N, 1.0)
    q = r.multivariate_normal(X[0], C[0], 400_000)
    q = q[(q - P[0]) @ N[0] > 0]
    assert mass[0] == pytest.approx(len(q) / 400_000, abs=0.005)
    assert np.allclose(Xc[0], q.mean(0), atol=1e-4) and np.allclose(Cc[0], np.cov(q.T), atol=3e-6)


def test_cut_leaves_nothing_across_the_plane():
    f = _splats()
    P, N = np.zeros((200, 3)), np.tile([0, 1.0, 0], (200, 1))
    g, side = S.cut(f, np.arange(200), P, N)
    X, C, _ = S.moments(g)
    reach = lambda x, c: (np.sqrt(c[:, 1, 1]) - np.abs(x[:, 1])).max()   # how far one sigma pokes through
    x0, c0, _ = S.moments(f)
    assert set(np.unique(side)) == {-1.0, 1.0} and S.count(g) > 200
    assert reach(X, C) < 0.3 * reach(x0, c0)
    h, side = S.cut(f, np.arange(0), P[:0], N[:0])
    assert S.count(h) == 200 and not side.any()


def test_moments_round_trip():
    f = _splats()
    X, C, o = S.moments(f)
    X2, C2, o2 = S.moments(S.with_moments(f, X, C, o))
    assert np.allclose(X, X2) and np.allclose(C, C2, atol=1e-10) and np.allclose(o, o2, atol=1e-5)


def test_triangulation_survives_a_bad_view():
    X = np.random.default_rng(0).normal(0, 0.05, (20, 3)) + [0, 1.5, 0]
    poses = [circular_orbit([0, 1.5, 0], 0.8, 0, 1, a, 0.0)[0] for a in (-30, -15, 0, 15, 30)]
    P = register.projections([{"rotation": np.asarray(R).tolist(), "position": p.tolist(), "fx": 2600, "fy": 2600, "cx": 512, "cy": 512}
                              for R, p in poses])
    q = np.einsum("vij,nj->vni", P, np.c_[X, np.ones(20)])
    uv = q[..., :2] / q[..., 2:]
    assert np.allclose(register.triangulate(P, uv)[0], X, atol=1e-6)
    uv[1] += 40
    assert np.abs(register.triangulate(P, uv, rounds=30)[0] - X).max() < 2e-3


def test_dataset_cameras_are_the_renders_cameras(tmp_path):
    from b2crig.visibility import colmap_lenses
    K = [Intrinsics(64, 48, 100.0, 100.0, 32.0, 24.0), Intrinsics(64, 48, 200.0, 200.0, 32.0, 24.0)]
    poses = [circular_orbit([0, 1, 0], 2, 10, 1, a, 0.0)[0] for a in (0, 40)]
    im = np.zeros((48, 64, 4), np.uint8)
    im[:24] = [50, 50, 50, 128]
    W.write_dataset(tmp_path, K, poses, ["a", "b"], [im, im])
    lenses, images = colmap_lenses(tmp_path)
    assert [lenses[c][2] for c, *_ in images] == [100, 200]
    for (_, Rw2c, t, _), (R, p) in zip(images, poses):
        assert np.allclose(-Rw2c.T @ t, p) and np.allclose(Rw2c.T @ W.GL, R)
    out = W.straight_alpha(im)
    assert out[0, 0].tolist() == [100, 100, 100, 128] and not out[-1].any()


def test_so3():
    w = torch.tensor(np.random.default_rng(0).normal(size=(5, 3)))
    assert np.allclose(track.exp_so3(w).numpy(), Rotation.from_rotvec(w.numpy()).as_matrix())
    assert torch.allclose(track.exp_so3(torch.zeros(2, 3, dtype=torch.float64)), torch.eye(3, dtype=torch.float64))


def _head_model(dims=(A.JAW, *A.SMILE, *A.PUCKER)):
    """A curved shell of landmarks; the listed expression dimensions are smooth local displacements, the rest nothing."""
    r, n = np.random.default_rng(0), A.N_MESH_LANDMARKS
    m = object.__new__(track._LandmarkModel)
    xy = r.uniform(-0.07, 0.07, (n, 2))
    xy[A.FOREHEAD], xy[A.CHIN] = [0, 0.085], [0, -0.085]
    m.rest = np.c_[xy, 0.1 - 6 * (xy ** 2).sum(1)]
    m.basis = np.zeros((n, 3, A.N_EXPR))
    for k in dims:
        c = r.uniform(-0.06, 0.06, 2)
        m.basis[:, :, k] = r.normal(0, 0.006, 3) * np.exp(-((xy - c) ** 2).sum(1) / (2 * 0.02 ** 2))[:, None]
    m.normals = G.normalized(np.c_[12 * xy, np.ones(n)])
    m.is_lip, m.weight = np.zeros(n, bool), np.ones(n)
    return m


def test_solver_recovers_pose_and_jaw(monkeypatch):
    # with the actor's offsets free, part of a clip's mean expression goes into them: held here, the answer is unique
    monkeypatch.setattr(track, "IDENTITY_WEIGHT", 1e6)
    monkeypatch.setattr(track, "SPARSE", 0.0)   # it shrinks what it recovers, by design
    m, T, focal, centre = _head_model(), 12, 1500.0, np.array([360.0, 640.0])
    jaw = 0.5 + 0.5 * np.sin(np.linspace(0, 6, T))
    R = Rotation.from_euler("yx", np.c_[np.linspace(-20, 20, T), np.linspace(-5, 5, T)], degrees=True).as_matrix() @ W.GL
    t = np.c_[np.linspace(-0.02, 0.02, T), np.zeros(T), np.full(T, 0.8)]
    P = np.einsum("tij,tnj->tni", R, m.rest + jaw[:, None, None] * m.basis[:, :, A.JAW]) + t[:, None]
    uv = np.concatenate([focal * P[..., :2] / P[..., 2:] + centre, np.zeros((T, 10, 2))], 1)
    R2, t2, e, err = track._solve(m, uv, centre, focal)
    turn = np.degrees(Rotation.from_matrix(np.einsum("tji,tjk->tik", R, R2)).magnitude())
    assert err < 2e-3 and turn.max() < 1.5 and np.abs(t2 - t).max() < 0.02
    assert np.abs(e[:, A.JAW] - jaw).max() < 0.08 and np.abs(np.delete(e, A.JAW, 1)).max() < 0.05


def test_closure_is_relative_to_the_actors_open_eyes():
    s = np.full(100, 0.2)
    s[50:54] = 0.7
    c = track._closure(s)
    assert c[:50].max() == 0 and c[50:54].min() > 0.95


def test_random_expressions_repeat_and_stay_in_range():
    a, ga = budget.random_expressions(20, 0, 1.2, extremes=True)
    b, gb = budget.random_expressions(20, 0, 1.2, extremes=True)
    assert a == b and np.array_equal(ga, gb) and len(a) == 20 and ga.shape == (20, 2)
    assert a[0] == {12: 1.2, 13: 1.2} and max(v for e in a for v in e.values()) <= 1.2


def test_track_file_round_trip(tmp_path):
    T = 5
    tr = track.Track(np.ones((T, 72)), np.zeros((T, 2)), np.zeros((T, 2)), np.tile(np.eye(3), (T, 1, 1)), np.zeros((T, 3)),
                     np.ones(T, bool), np.array([720, 1280]), 1212.0, 16.0, 0.002)
    tr.save(tmp_path / "t.npz")
    got = track.Track.load(tmp_path / "t.npz")
    assert got.focal == 1212.0 and got.fps == 16.0 and np.array_equal(got.expr, tr.expr) and got.size.tolist() == [720, 1280]


def test_follow_reports_still_channels_as_none(tmp_path):
    names = ["eyeBlinkLeft", "eyeBlinkRight", "eyeLookOutLeft", "eyeLookInRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight"]
    L = np.zeros((20, A.N_MESH_LANDMARKS + 10, 2))
    L[:, A.FOREHEAD, 1], L[:, A.CHIN, 1], L[:, 14, 1] = -50, 50, 10 * np.abs(np.sin(np.arange(20)))
    for n in ("a", "b"):
        np.savez(tmp_path / f"{n}.npz", landmarks=L, blendshapes=np.zeros((20, len(names))), names=names, ok=np.ones(20, bool))
    r = evaluate.follow(tmp_path / "a.npz", tmp_path / "b.npz")
    assert r["frames"] == 20 and r["lip_opening"] == 1.0 and r["blink"] is None and r["mouth_width"] is None


def test_ict_asset_covers_the_ranges_used():
    N, J, F = A.load_ict()
    assert N.shape == J.shape and F.max() < len(N) and A.ICT_TEETH_LOWER[1] <= len(N) and max(A.ICT_LANDMARKS) < len(N)
    assert (A.ASSETS / "ICT-FaceKit_LICENSE").exists()


def test_detect_runs_without_the_package_dependencies():
    """The mediapipe interpreter need not have torch, scipy or plyfile."""
    code = ("import sys\nfor m in ('torch', 'scipy', 'plyfile', 'b2cgltf'): sys.modules[m] = None\n"
            "import b2crig.face.detect")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).resolve().parents[1])


def test_detect_failure_carries_its_message(tmp_path, monkeypatch):
    monkeypatch.setenv("B2C_MEDIAPIPE_PYTHON", sys.executable)
    with pytest.raises(RuntimeError, match=r"face detection \(video\) failed"):
        detect.run("video", tmp_path / "missing.mp4", tmp_path / "o.npz")


def test_open_refuses_a_directory_that_is_not_a_face(tmp_path):
    with pytest.raises(FileNotFoundError, match="face_rig"):
        W.FaceDir.open(tmp_path)
    (tmp_path / "face.json").write_text(json.dumps({"subject": "x", "splat": "y"}))
    with pytest.raises(FileNotFoundError):
        W.FaceDir.open(tmp_path)


def test_teeth_stay_behind_a_lip_that_sinks_into_them():
    from types import SimpleNamespace
    from b2crig.face import rig as FR
    x, y = np.meshgrid(np.linspace(-0.04, 0.04, 41), np.linspace(-0.03, 0.03, 31))
    i = np.arange(31 * 41).reshape(31, 41)
    F = np.concatenate([np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:]], -1).reshape(-1, 3),
                        np.stack([i[:-1, :-1], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 3)])
    flat = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    teeth = np.stack(np.meshgrid(np.linspace(-0.02, 0.02, 30), np.linspace(-0.004, 0.004, 9), [-0.005]), -1).reshape(-1, 3)
    skin = np.stack([flat, flat - [0, 0, 0.009]])                    # at rest; then 4 mm behind the teeth
    R = np.stack([np.eye(3), Rotation.random(random_state=5).as_matrix()])
    t = np.array([[0, 0, 0], [0.3, 1.0, -0.2]])
    world = lambda P: np.einsum("tij,tvj->tvi", R, P) + t[:, None]
    own = [SimpleNamespace(name="face", kind="skin"), SimpleNamespace(name="mouth_upper", kind="mouth")]
    parts = [world(skin), world(np.stack([teeth, teeth]))]
    before = [p.copy() for p in parts]
    FR.FaceRig._teeth_behind_skin(SimpleNamespace(own=own, mouth_centre=np.zeros(3)), parts, before[0], F, R, t)
    assert all(np.array_equal(p[0], b[0]) for p, b in zip(parts, before))   # clear at rest: untouched
    lip, tooth = [(p[1] - t[1]) @ R[1] for p in parts]
    assert np.allclose(lip[:, :2], flat[:, :2]) and np.allclose(tooth[:, :2], teeth[:, :2])   # depth only
    over = (np.abs(flat[:, 0]) < 0.018) & (np.abs(flat[:, 1]) < 0.0045)
    assert lip[over, 2].min() - tooth[:, 2].max() > 0.8 * FR.LIP_CLEARANCE


def test_background_splats_take_their_neighbours_label():
    from b2crig.face import surgery
    f = _splats(40)
    f["x"][:20] += 1.0
    f["seg_label"] = np.r_[np.full(20, 6.0), np.full(20, 13.0)].astype(np.float32)
    f["seg_label"][[3, 30]] = A.HEAD_RIGID
    surgery._name_background(f)
    assert (f["seg_label"][:20] == 6).all() and (f["seg_label"][20:] == 13).all()


def test_bounded_step_meets_the_optimality_conditions():
    r = np.random.default_rng(3)
    A = r.normal(size=(20, 30, 12))
    H, g = torch.as_tensor(np.einsum("tni,tnj->tij", A, A)), torch.as_tensor(r.normal(0, 20, (20, 12)))
    lo, hi = torch.full_like(g, -0.2), torch.full_like(g, 0.4)
    lo[:, :3], hi[:, :3] = -np.inf, np.inf
    x = track._bounded_step(H, g, lo, hi, passes=40)
    grad = (H @ x[..., None])[..., 0] + g
    low, high = x <= lo + 1e-12, x >= hi - 1e-12
    assert low.any() and high.any() and (x >= lo).all() and (x <= hi).all()
    assert grad[~low & ~high].abs().max() < 1e-8 and (grad[low] >= -1e-8).all() and (grad[high] <= 1e-8).all()
