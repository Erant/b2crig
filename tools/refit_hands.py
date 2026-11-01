"""Refit a subject file's hands to its splat (b2crig/rig/hand_refit.py) and write the refit subject file.

    .venv/bin/python tools/refit_hands.py SUBJECT.glb OUT.glb [--iters 300] [--no-gate] [--device cuda]

SUBJECT.glb is the unrigged subject file (b2crunner's subject_unrigged.glb): its body's MHR hand is the SAM 3D Body
single-image estimate and can sit beside the fingers the splat has (palms-hana's index: 10 of ~2700 skin splats within
12 mm of its axis). The 54 finger slots are refit to the splat per hand and a hand keeps its refit only when its
chamfer drops and no finger's axis count falls (`--no-gate` keeps both regardless). OUT.glb is the subject file with the
body's bind mesh, joint binds, inverse bind matrices and B2C_mhr model_params rewritten (subject.write_hands), the
splat and everything else unchanged; with no hand accepted it is a copy. Prints a one-line JSON report last.
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from plyfile import PlyData

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from b2crig import subject  # noqa: E402
from b2crig.rig import hand_refit as HR  # noqa: E402
from b2crig.rig.mhr import MHRBody  # noqa: E402


def refit_subject(subject_glb: Path, out_glb: Path, iters: int = 300, gate: bool = True, device: str = "cuda") -> dict:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        subject.mhr_npz(subject_glb, td / "mhr.npz")
        subject.splat_ply(subject_glb, td / "scene.ply", td / "mhr.npz")
        v = PlyData.read(str(td / "scene.ply"))["vertex"]
        P = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
        op = 1 / (1 + np.exp(-np.asarray(v["opacity"], np.float64)))
        glove = np.rint(np.asarray(v["seg_label"])).astype(int) == 1
        body = MHRBody(td / "mhr.npz", device=device)
        fit = HR.refit(body, P, op, glove, iters=iters)
        keep = {s: (HR.accept(fit["report"][s]) if gate else True) for s in "rl"}
        rep = {"kept": keep, "hands": {s: {k: [round(x, 5) if isinstance(x, float) else x for x in val]
                                           for k, val in fit["report"][s].items()} for s in "rl"}}
        if any(keep.values()):
            rep |= subject.write_hands(subject_glb, out_glb, HR.apply(body, fit, keep), device=device)
        else:
            shutil.copyfile(subject_glb, out_glb)
    return rep


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("subject", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--no-gate", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    rep = refit_subject(a.subject, a.out, a.iters, not a.no_gate, a.device)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
