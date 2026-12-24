"""b2crig's steps on the b2c glTF files (~/Projects/b2cgltf/SPEC.md; b2crig/export/gltf.py).

    .venv/bin/python tools/export_gltf.py rig work/<s> [--subject RUN/ply/scene.glb] [--splat PLY]
        [--faces PLY's .alt] [--out OUT]
    .venv/bin/python tools/export_gltf.py clip work/<s> MOTION.npz[:NAME] ... [--subject RIGGED.glb] [--no-residual]
        [--check-cage NAME=CAGE ...]
    .venv/bin/python tools/export_gltf.py face work/<s> --subject RIGGED.glb [--out OUT]
    .venv/bin/python tools/export_gltf.py validate FILE ...

rig: enhances b2crunner's unrigged subject file (default: the run's ply/scene.glb, the run from work/subjects.json;
written by b2crunner) with b2crig's rig into work/<s>/gltf/scene.glb (or --out), so it can be re-run. --splat rigs a
splat b2crig retrained (it supersedes the delivered one); --faces the cage faces tools/tidy_splat.py chose for it.
clip: writes work/<s>/gltf/<name>.clip.glb per motion. --check-cage compares b2crig's posed cage with an existing
clip cage file. face: adds the face rig and the hair shell (SPEC 5.4, 5.5) to a file whose face was rigged before the
file kept them, so it can be animated anew; in place without --out. validate: the Khronos validator check of SPEC 8 (B2C_GLTF_VALIDATOR).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import b2cgltf  # noqa: E402
from b2cgltf.validate import validate  # noqa: E402

from b2crig import evaluate  # noqa: E402
from b2crig.export import gltf  # noqa: E402

ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
r = sub.add_parser("rig"); r.add_argument("subject_dir", type=Path); r.add_argument("--subject", type=Path)
r.add_argument("--splat", type=Path); r.add_argument("--faces", type=Path); r.add_argument("--out", type=Path)
c = sub.add_parser("clip"); c.add_argument("subject_dir", type=Path); c.add_argument("motions", nargs="+")
c.add_argument("--subject", type=Path); c.add_argument("--no-residual", action="store_true")
c.add_argument("--check-cage", nargs="*", default=[])
f = sub.add_parser("face"); f.add_argument("subject_dir", type=Path); f.add_argument("--subject", type=Path, required=True)
f.add_argument("--out", type=Path)
v = sub.add_parser("validate"); v.add_argument("files", nargs="+", type=Path)
a = ap.parse_args()

if a.cmd == "rig":
    run = Path(json.loads((a.subject_dir.parent / "subjects.json").read_text())[a.subject_dir.name])
    subj = a.subject or run / "ply" / "scene.glb"
    out = a.out or a.subject_dir / "gltf" / "scene.glb"
    out.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(gltf.rig(subj, a.subject_dir, out, splat_ply=a.splat, faces=a.faces), indent=1))
elif a.cmd == "clip":
    subj = a.subject or a.subject_dir / "gltf" / "scene.glb"
    checks = dict(s.split("=", 1) for s in a.check_cage)
    for spec in a.motions:
        p, _, name = spec.partition(":")
        name = name or Path(p).stem
        out = subj.parent / f"{name}.clip.glb"
        rep = gltf.clip(subj, a.subject_dir, Path(p), name, out, residual=not a.no_residual,
                        subject_uri=os.path.relpath(subj, out.parent))
        if name in checks:
            from b2cgltf.b2crig import clip as GC
            posed = GC.pose(b2cgltf.load(subj), b2cgltf.load(out))
            ref = evaluate.read_cage(Path(checks[name])).posed.astype(np.float64)
            d = np.linalg.norm(posed - ref, axis=-1) * 1e3
            rep["vs_cage_mm_max"] = float(d.max())
        print(json.dumps(rep, indent=1))
elif a.cmd == "face":
    print(json.dumps(gltf.add_face(a.subject, a.subject_dir, a.out or a.subject), indent=1))
else:
    for f in a.files:
        rep = validate(f)
        print(f"{f}: ok ({rep['issues']['numErrors']} allowed errors, {rep['issues']['numWarnings']} warnings, validator {rep['validatorVersion']})")
