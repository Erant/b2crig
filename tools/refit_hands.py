"""Refit the canonical hands' finger slots to the delivered splat: a two-way chamfer between the posed hand mesh and
the opaque splats around it.

    .venv/bin/python tools/refit_hands.py SUBJECT_DIR SPLAT.ply [--out mhr.npz] [--iters 300] [--reg 0.02]

SUBJECT_DIR holds mhr.npz (b2crig/subject.py). The 54 hand model params (mhr.npz `hand_idx`: the fingers, from the
capture's SAM 3D Body fit) are the only free variables, held inside MHR's own limits and pulled gently to their start;
the arm, wrist and body stay. The loss: every opaque splat near a hand to its nearest hand-mesh vertex, and every
hand-mesh vertex to its nearest splat, each clamped at 1.5 cm so a stray splat cannot drag a finger.

Why: a splayed capture's SAM fit can leave a finger's bones beside the finger (palms-hana: 10 of ~2700 skin splats
within 12 mm of the index axis, brawler-hana 383). Each splat takes its skinning from the cage faces beside it, so such
a finger's splats follow a neighbour's bones and shear across the hand when the fingers curl. Writes the refitted
mhr.npz (model_params, verts_world, joints_world) and keeps the input as <out>.orig.npz. The cage, layers and the
containment have to be rebuilt from it (rig_subject does, when this runs first).
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import torch
from plyfile import PlyData
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from b2crig.rig.contain import hand_vertices  # noqa: E402
from b2crig.rig.mhr import MHRBody  # noqa: E402
from b2crig.rig.skeleton import FINGERS  # noqa: E402

CLAMP = 0.015   # m


def axis_counts(J: np.ndarray, P: np.ndarray, side: str, radius: float = 0.012) -> list[int]:
    """Opaque skin-ish splats within `radius` of each finger's knuckle-to-tip axis (index, middle, ring, pinky, thumb)."""
    ds = []
    for f in ("index", "middle", "ring", "pinky", "thumb"):
        ids = FINGERS[f"{side}_{f}"]
        a, b = J[ids[0]], J[ids[-1]]
        ax = b - a
        L = np.linalg.norm(ax)
        rel = P - a
        t = np.clip(rel @ (ax / L), 0, L)
        ds.append(np.linalg.norm(rel - t[:, None] * (ax / L), axis=1))
    ds = np.stack(ds, 1)
    k, dmin = ds.argmin(1), ds.min(1)
    return [int(((k == i) & (dmin < radius)).sum()) for i in range(5)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("subject", type=Path)
    ap.add_argument("splat", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="default: SUBJECT_DIR/mhr.npz (the input is kept as mhr.orig.npz)")
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--reg", type=float, default=0.02, help="weight on the squared param change")
    ap.add_argument("--radius", type=float, default=0.04, help="splats this near a hand's mesh are its targets (m)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    src = a.subject / "mhr.npz"
    out = a.out or src
    body = MHRBody(src, device=a.device)
    dev = body.device
    hv = hand_vertices(src)
    v = PlyData.read(str(a.splat))["vertex"]
    P = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    op = 1 / (1 + np.exp(-np.asarray(v["opacity"], np.float64)))
    V0 = np.load(src)["verts_world"].astype(np.float64)
    hand_ids = np.concatenate([hv["r"], hv["l"]])
    near = cKDTree(V0[hand_ids]).query(P)[0] < a.radius
    tgt = torch.as_tensor(P[near & (op > 0.3)], dtype=torch.float32, device=dev)
    hids = torch.as_tensor(hand_ids, device=dev)
    print(f"{len(tgt)} target splats near {len(hand_ids)} hand vertices")

    hi_idx = body.hand_idx.long()
    lo, hi = body.param_limits()
    lo, hi = lo[hi_idx], hi[hi_idx]
    p0 = body.model_params0[0, hi_idx].clone()
    d = torch.zeros_like(p0, requires_grad=True)

    def forward(delta):
        mp = body.model_params0.clone()
        mp[0, hi_idx] = torch.minimum(torch.maximum(p0 + delta, lo), hi)
        verts, skel = body.mhr(body.shape, mp, body.expr)
        return (verts[0] / 100) @ body._A.T + body._t, (skel[0, :, :3] / 100) @ body._A.T + body._t, mp

    def chamfer(Vh):
        D = torch.cdist(tgt, Vh)
        return D.min(1).values.clamp(max=CLAMP).mean() + D.min(0).values.clamp(max=CLAMP).mean()

    def report(tag, delta):
        with torch.no_grad():
            Vp, Jp, _ = forward(delta)
            c = chamfer(Vp[hids]).item()
        Jn, Pn = Jp.cpu().numpy(), P[near & (op > 0.3)]
        print(f"{tag}: chamfer {c * 1000:.2f} mm  splats within 12 mm of each finger axis (i/m/r/p/t) "
              f"r {axis_counts(Jn, Pn, 'r')}  l {axis_counts(Jn, Pn, 'l')}")

    report("before", d)
    opt = torch.optim.Adam([d], lr=0.02)
    for it in range(a.iters):
        Vp, _, _ = forward(d)
        loss = chamfer(Vp[hids]) + a.reg * (d ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if it % 50 == 0:
            print(f"  iter {it}: loss {loss.item() * 1000:.3f}", flush=True)
    report("after", d)
    with torch.no_grad():
        Vp, Jp, mp = forward(d)
    print(f"max |param change| {d.abs().max().item():.2f} rad, mean {d.abs().mean().item():.3f}")
    z = dict(np.load(src, allow_pickle=True))
    if out == src:
        shutil.copy(src, src.with_name("mhr.orig.npz"))
    else:
        shutil.copy(src, out.with_name(out.stem + ".orig.npz"))
    z["model_params"] = mp[0].cpu().numpy().astype(np.float32)
    z["verts_world"] = Vp.cpu().numpy().astype(np.float32)
    z["joints_world"] = Jp.cpu().numpy().astype(np.float32)
    np.savez(out, **z)
    print("wrote", out)


if __name__ == "__main__":
    main()
