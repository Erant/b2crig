"""The dense face distilled to a fixed number of splats.

The seeds are merged by b2ctrain's lod-merge (never across a cage layer) to a share of the head's budget, the head's own
splats to the rest, and both are trained together, posed by the cage, on two kinds of renders: the delivered splat all
around the head in the neutral pose, and the dense face over random expressions. The count is fixed; relocation moves
splats that do little to where they are needed. Only the head is trained, the body is carried over untouched."""
from __future__ import annotations

import shutil

import numpy as np

from .. import b2ctrain as B
from ..cameras import Intrinsics, circular_orbit
from . import anatomy as A
from . import splats as S
from .rig import FaceRig
from .workspace import FaceDir, pose_expressions, render, run_b2ctrain, write_dataset

SIZE = (512, 640)
RADIUS = 0.9
MIN_SEEDS = 9000               # fewer cannot carry lips, lids, eyes and mouth
TRAIN_EXPRESSIONS, VIEWS_PER_EXPRESSION = 26, 7
EXPRESSION_FOCALS = (1900, 1900, 1300, 1900, 700, 1900, 1300)


def head_centre(rig: FaceRig) -> np.ndarray:
    return rig.mouth_centre + [0, 0.045, -0.04]


def random_expressions(n: int, seed: int, blink: float, extremes: bool = False) -> tuple[list[dict], np.ndarray]:
    """n expressions (jaw, one other movement, sometimes a blink) and gazes [n, 2]; `extremes` first lists each movement
    at its full amplitude."""
    r = np.random.default_rng(seed)
    out = [dict.fromkeys(A.BLINK, blink), {A.JAW: 1.0}, {A.JAW: 0.5}, {**dict.fromkeys(A.SMILE, 0.8), A.JAW: 0.1},
           {**dict.fromkeys(A.GRIN, 0.8), A.JAW: 0.15}, {**dict.fromkeys(A.PUCKER, 0.8), A.JAW: 0.2}] if extremes else []
    while len(out) < n:
        e = {}
        if r.random() < 0.8:
            e[A.JAW] = r.uniform(0.05, 0.9)
        dims = [A.SMILE, A.GRIN, A.PUCKER, None][r.choice(4)]
        amp = r.uniform(0.2, 0.8)
        if dims:
            e |= dict.fromkeys(dims, amp)
        if r.random() < 0.35:
            e |= dict.fromkeys(A.BLINK, r.uniform(0.4, 1) * blink)
        out.append(e)
    r = np.random.default_rng(seed + 9)
    return out, np.where(r.random((n, 1)) < 0.6, r.uniform(-14, 14, (n, 2)) * [1, 0.4], 0)


def distill(dense: dict, anchored: np.ndarray, rig: FaceRig, d: FaceDir, extra: float = 0.0, iters: int = 5000,
            log=print) -> dict:
    """`dense` (refit.refit; `anchored` marks its seeds) at (1 + extra) x the delivered splat's count."""
    w = d.work / "budget"
    shutil.rmtree(w, ignore_errors=True)
    w.mkdir(parents=True)
    delivered = S.load(d.splat)
    keys = [k for k in delivered if k in dense]
    fields = lambda f, idx: {k: f[k][idx] for k in keys}
    head = {n: _head(f, rig) for n, f in (("dense", dense), ("delivered", delivered))}
    S.write_ply(w / "teacher.ply", fields(dense, head["dense"]))
    S.write_ply(w / "neutral.ply", fields(delivered, head["delivered"]))
    rest = fields(dense, ~head["dense"])

    expressions, gaze = random_expressions(TRAIN_EXPRESSIONS, 0, d.blink, extremes=True)
    posed = rig.pose(pose_expressions(rig.body, expressions), gaze=gaze)
    frames = [f"t{i:02d}" for i in range(len(posed))]
    B.write_cage(w / "train.b2ccage", rig.layers(), posed, frames)
    _write_views(w, rig, posed, frames)

    budget = int(S.count(delivered) * (1 + extra)) - S.count(rest)
    own, seeds = fields(dense, head["dense"] & ~anchored), fields(dense, head["dense"] & anchored)
    n_seeds = min(max(budget - S.count(own), MIN_SEEDS), S.count(seeds))
    if budget <= n_seeds:
        raise RuntimeError(f"the head's budget of {budget} splats leaves none for the head itself (the face needs {n_seeds})")
    init = [_merge(w, "own", own, min(budget - n_seeds, S.count(own))), _merge(w, "seeds", seeds, n_seeds)]
    common = [k for k in init[0] if k in init[1]]
    init = S.concat([{k: p[k] for k in common} for p in init])
    out = _train(w, init, iters)
    out = S.concat([{k: f[k] for k in out if k in rest} for f in (out, rest)])
    log(f"  head {S.count(init)} splats ({n_seeds} of them seeds), in all {S.count(out)} "
        f"({100 * (S.count(out) / S.count(delivered) - 1):+.1f} % against the delivered splat)")
    return out


def restore_head(level: dict, merged: dict, rig: FaceRig, d: FaceDir, iters: int = 3000) -> dict:
    """An LOD level with its face trained last, as the full splat's is: `level` comes from a fine-tune that never opens the
    mouth, `merged` is what that started from. The head of `level`, with the face's own splats as merged, is trained on
    views of the finished face (d.face); the body is carried over untouched."""
    w = d.work / "levels"
    if not (w / "dataset" / "images.txt").exists():
        w.mkdir(parents=True, exist_ok=True)
        face = S.load(d.face)
        face = S.take(face, _head(face, rig))
        for name in ("teacher", "neutral"):
            S.write_ply(w / f"{name}.ply", face)
        expressions, gaze = random_expressions(TRAIN_EXPRESSIONS, 0, d.blink, extremes=True)
        posed = rig.pose(pose_expressions(rig.body, expressions), gaze=gaze)
        frames = [f"t{i:02d}" for i in range(len(posed))]
        B.write_cage(w / "train.b2ccage", rig.layers(), posed, frames)
        _write_views(w, rig, posed, frames)
    own = [k for k in level if k in merged]
    of_face = lambda f: f["seg_label"] >= A.LIP_LOWER
    head = _head(level, rig) & ~of_face(level)
    init = S.concat([{k: f[k][m] for k in own} for f, m in ((level, head), (merged, of_face(merged)))])
    rest = S.take(level, ~_head(level, rig) & ~of_face(level))
    out = _train(w, init, iters)
    return S.concat([{k: f[k] for k in own if k in out} for f in (out, rest)])


def _train(w, init: dict, iters: int) -> dict:
    """`init` on w/dataset, its views posed by w/train.b2ccage, at a fixed count."""
    S.write_ply(w / "dataset" / "init.ply", init)
    run_b2ctrain([w / "dataset", "--total-train-iters", iters, "--export-every", iters, "--export-path", w,
                  "--export-name", "out.ply", "--sh-degree", 3, "--cage", w / "train.b2ccage", "--cage-max-growth", f"{B.CAGE_MAX_GROWTH:g}",
                  "--growth-stop-iter", 0, "--split-at-screen-size", 0, "--max-splats", S.count(init), "--mean-noise-weight", 0,
                  "--background-color", ".5,.5,.5", "--background-noise-strength", ".5"], w / "train.log")
    out = S.load(w / "out.ply")
    if "seg_label" not in out:
        raise RuntimeError("b2ctrain exported no seg_label: it predates per-splat labels")
    return out


def _head(f: dict, rig: FaceRig) -> np.ndarray:
    X, mid = S.xyz(f), rig.mouth_centre
    return (X[:, 1] > mid[1] - 0.085) & (np.linalg.norm(X - (mid + [0, 0.05, -0.07]), axis=1) < 0.24)


def _merge(w, name: str, f: dict, n: int) -> dict:
    if n >= S.count(f):
        return f
    S.write_ply(w / f"{name}.ply", f)
    run_b2ctrain(["lod-merge", "--splat", w / f"{name}.ply", "--count", n, "--out", w / f"{name}_merged.ply",
                  "--cage", w / "train.b2ccage"], w / f"{name}_merge.log")
    return S.load(w / f"{name}_merged.ply")


def _write_views(w, rig: FaceRig, posed: np.ndarray, frames: list[str]) -> None:
    """The training set. A view named <frame>@<n> is trained posed by the cage's <frame>, any other in the neutral pose."""
    at = lambda el, az: circular_orbit(head_centre(rig), RADIUS, float(el), 1, float(az), 0.0)[0]
    lens = lambda f: Intrinsics(*SIZE, float(f), float(f), SIZE[0] / 2, SIZE[1] / 2)
    r = np.random.default_rng(1)
    around = [(az, el) for el in (-20, 10, 40) for az in range(0, 360, 24)]
    neutral = [(f"n{i:03d}", at(el, az + el), 1300) for i, (az, el) in enumerate(around)]
    neutral += [(f"nf{i:02d}", at(r.uniform(-15, 20), -55 + 10 * i), 1900) for i in range(12)]
    moving = [(f"{n}@{j}", at(r.uniform(-20, 25), np.clip(r.normal(0, 32), -75, 75)), f, i)
              for i, n in enumerate(frames) for j, f in enumerate(EXPRESSION_FOCALS[:VIEWS_PER_EXPRESSION])]
    images = []
    for name, views, cage in (("neutral", neutral, None), ("teacher", moving, (rig.layers(), posed[[v[3] for v in moving]]))):
        K = [lens(v[2]) for v in views]
        images += render(w / f"{name}.ply", w / name, K[0], [v[1] for v in views], [v[0] for v in views], cage=cage,
                         background=(0, 0, 0), per_view=K)
    views = neutral + moving
    write_dataset(w / "dataset", [lens(v[2]) for v in views], [v[1] for v in views], [v[0] for v in views], images)
