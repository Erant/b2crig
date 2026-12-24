"""Give a trained splat a drivable face: lips that part, a mouth interior, lids that shut, eyes that turn.

    .venv/bin/python tools/face_rig.py SUBJECT FACE_DIR [--extra 0.05] [--check]

SUBJECT is b2crunner's subject file (ply/scene.glb) or a b2crig subject directory (work/<subject>). FACE_DIR gets
face.ply, the splat to use, with at most the delivered splat's count unless --extra allows a share more, and binding.alt,
which goes with it when the arms move; tools/face_drive.py animates the face. About 3 minutes on a 4070 Ti. How it
works and what it cannot do: docs/face-rig.md.
"""
import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from b2crig import subject  # noqa: E402
from b2crig.face import build, evaluate  # noqa: E402
from b2crig.face.workspace import FaceDir  # noqa: E402


def inputs(src: Path, out: Path) -> tuple[Path, Path]:
    """-> subject directory (mhr.npz, cages/), delivered splat"""
    work = out / "work" / "input"
    S, splat = work / "subject", work / "run" / "ply" / "scene.ply"
    S.mkdir(parents=True, exist_ok=True)
    if src.is_dir():   # a copy: the hair shell replaces a cage layer
        run = Path(json.loads((src.parent / "subjects.json").read_text())[src.name])
        for name in ("mhr.npz", "layers.json", "hair.json", "stable_faces.npy"):
            if (src / name).exists():
                shutil.copy(src / name, S / name)
        shutil.copytree(src / "cages", S / "cages", dirs_exist_ok=True)
        return S, run / "ply" / "scene.ply"
    splat.parent.mkdir(parents=True, exist_ok=True)
    subject.mhr_npz(src, S / "mhr.npz")
    subject.splat_ply(src, splat, S / "mhr.npz")
    (work / "subjects.json").write_text(json.dumps({S.name: str(work / "run")}))
    subprocess.run([sys.executable, str(ROOT / "tools" / "build_layers.py"), str(S)], check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    return S, splat


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subject", type=lambda p: Path(p).resolve())
    ap.add_argument("out", type=lambda p: Path(p).resolve(), metavar="FACE_DIR")
    ap.add_argument("--extra", type=float, default=0.0, help="splats over the delivered count, as a share of it (0.05 = 5 %%)")
    ap.add_argument("--check", action="store_true", help="measure the result (about a minute more)")
    a = ap.parse_args()
    if not a.subject.exists():
        ap.error(f"no {a.subject}")
    if not 0 <= a.extra <= 1:
        ap.error("--extra is a share of the splat count, 0..1")
    a.out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    d = FaceDir.create(a.out, *inputs(a.subject, a.out))
    rig, report = build.build(d, a.extra)
    if a.check:
        report["rest_pose_db"] = evaluate.rest_pose(rig, d, d.face)
        report["expressions_db"] = evaluate.expressions(rig, d, d.face)
        report["readback"] = evaluate.readback(rig, d, d.face)
        d.save_meta(**report)
    print(json.dumps({"out": str(d.face), **report, "seconds": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
