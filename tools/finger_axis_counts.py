"""How well a subject's MHR fingers sit on its finger splats: per finger, the opaque non-glove splats within 12 mm of the
finger's knuckle-to-tip axis (canonical pose), for each hand.

    .venv/bin/python tools/finger_axis_counts.py MHR.npz SPLAT.ply [--glove-label 1]

Splats counted: opacity > 0.3, within 9 cm of the middle knuckle, not labelled `--glove-label` (Apparel). Output
`r: off-axis N% n=... i/m/r/p/t [...]`. A healthy fit has a few hundred per finger (palms-noir 565/654/428/207/591
right); palms-hana's SAM 3D fit had index 10 / pinky 34, the signature of fingers beside their splats. The off-axis
share alone does not separate good from bad fits (closed-hand brawlers are 50-87%): read the per-finger counts.
"""
import sys
from pathlib import Path

import numpy as np
from plyfile import PlyData

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from b2crig.rig.skeleton import FINGERS  # noqa: E402

mhr, ply = Path(sys.argv[1]), Path(sys.argv[2])
glove = int(sys.argv[sys.argv.index("--glove-label") + 1]) if "--glove-label" in sys.argv else 1
J = np.load(mhr)["joints_world"]
v = PlyData.read(str(ply))["vertex"]
P = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
op = 1 / (1 + np.exp(-np.asarray(v["opacity"], np.float64)))
lab = np.rint(np.asarray(v["seg_label"])).astype(int) if "seg_label" in v.data.dtype.names else np.zeros(len(P), int)
for s in "rl":
    near = (np.linalg.norm(P - J[FINGERS[f"{s}_middle"][0]], axis=1) < 0.09) & (op > 0.3) & (lab != glove)
    ds = []
    for f in ("index", "middle", "ring", "pinky", "thumb"):
        ids = FINGERS[f"{s}_{f}"]
        a, b = J[ids[0]], J[ids[-1]]
        ax = (b - a) / np.linalg.norm(b - a)
        rel = P[near] - a
        t = np.clip(rel @ ax, 0, np.linalg.norm(b - a))
        ds.append(np.linalg.norm(rel - t[:, None] * ax, axis=1))
    ds = np.stack(ds, 1)
    k, dmin = ds.argmin(1), ds.min(1)
    print(f"{s}: off-axis {100 * (dmin >= 0.012).mean():.0f}% n={near.sum()} i/m/r/p/t "
          f"{[int(((k == i) & (dmin < 0.012)).sum()) for i in range(5)]}")
