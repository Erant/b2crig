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
from b2crig.face import blink, budget, evaluate, finish, mouth, refit, register, seeds, splats, surgery  # noqa: E402
from b2crig.face.rig import FaceRig  # noqa: E402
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

    seconds, t0 = {}, time.time()

    def stage(name, fn, *args, **kw):
        t = time.time()
        print(f"face_rig: {name}", flush=True)
        out = fn(*args, **kw)
        seconds[name] = round(time.time() - t, 1)
        return out

    d = FaceDir.create(a.out, *stage("inputs", inputs, a.subject.resolve(), a.out))
    body = d.body()
    landmarks = stage("register", register.register, d, body)
    rig = stage("rig", FaceRig.build, d, body)
    f = stage("surgery", surgery.separate, splats.load(d.splat), rig)
    f, palette = stage("seeds", seeds.seed, f, rig, d)
    rig.save(d.rig)
    f = stage("mouth", mouth.add_mouth, f, rig, palette)
    f = stage("clear", refit.clear_openings, f, rig)
    anchored = f["anchored"] > 0
    dense = stage("refit", refit.refit, f, rig, d)
    splats.write_ply(d.dense, dense)
    d.save_meta(blink=stage("blink", blink.closing_amplitude, dense, rig, d))
    face = stage("budget", budget.distill, dense, anchored, rig, d, extra=a.extra)
    splats.write_ply(d.work / "face_unfinished.ply", face)
    face = stage("finish", finish.finish, face, rig, d)
    splats.write_ply(d.face, face)
    stage("sheet", evaluate.sheet, rig, d, d.face, d.root / "sheet.png")
    report = {"splats": splats.count(face), "delivered_splats": splats.count(splats.load(d.splat)), "landmarks": landmarks}
    if a.check:
        report["rest_pose_db"] = stage("check rest pose", evaluate.rest_pose, rig, d, d.face)
        report["expressions_db"] = stage("check expressions", evaluate.expressions, rig, d, d.face)
        report["readback"] = stage("check readback", evaluate.readback, rig, d, d.face)
    d.save_meta(**report, seconds={**seconds, "total": round(time.time() - t0, 1)})
    print(json.dumps({"out": str(d.face), **report, "seconds": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
