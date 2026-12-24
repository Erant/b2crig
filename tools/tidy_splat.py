"""Make a rigged subject's splat fit for poses its capture never showed: rig/recolour.py and rig/armpit.py.

    .venv/bin/python tools/tidy_splat.py work/<subject> IN.ply OUT.ply

Drops loose splats, recolours those no view settled by their Sapiens2 tag, and decides per splat whether it moves with an
arm or the body. Writes OUT.ply and beside it OUT.alt, the cage faces some splats follow instead of the nearest
(b2ctrain's --alt-binding; `export_gltf.py rig --faces`). About a minute on a 4070 Ti.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from b2crig.face import splats  # noqa: E402
from b2crig.rig import armpit, layered, recolour  # noqa: E402
from b2crig.rig.binding import write_alt  # noqa: E402
from b2crig.rig.mhr import MHRBody  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subject", type=Path)
    ap.add_argument("inp", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    body, base = MHRBody(a.subject / "mhr.npz"), layered.load_layers(a.subject)
    f = recolour.by_tag(recolour.crumbs(splats.load(a.inp), body.verts_canon))
    sides = armpit.sides(f, body, layered.cage_layers(body, base), base)
    f, kept = recolour.behind_arms(f, sides.arm, sides.loose)
    face = sides.take(kept).face
    splats.write_ply(a.out, f)
    write_alt(a.out.with_suffix(".alt"), np.flatnonzero(face >= 0), face[face >= 0], 1.0)


if __name__ == "__main__":
    main()
