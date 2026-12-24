"""A video's motion on a rigged subject: one clip file (b2cgltf SPEC 6).

    .venv/bin/python tools/animate_subject.py SUBJECT.glb VIDEO_DIR OUT.clip.glb [--name NAME] [--no-face]
                                              [--web OUT.clip.zip] [--work DIR]

VIDEO_DIR holds what was seen in the video (b2crunner's `animate` workflow writes it): frames/*.png, video_fit.npz
(SAM-3D-Body per frame, b2crunner tools/video_fit) and video.json {fps, focal, width, height}. SUBJECT.glb is all
that is needed of the subject (b2crig/rigged.py). The face is followed when it is rigged and the video shows one; when the
video does not, the report's `face.error` says why and the body is animated alone. --web also writes the small web form (SPEC 10.2). Prints one JSON report line last.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from b2crig import rigged  # noqa: E402


def face_track(s: rigged.Rigged, video: Path, work: Path, meta: dict):
    """-> (Track, FaceRig, blink), report"""
    from b2crig.face import detect
    from b2crig.face.track import track
    actor = work / "actor.npz"
    detect.run("follow", (video / "frames").resolve(), (video / "video_fit.npz").resolve(), actor, "--focal", meta["focal"],
               "--fps", meta["fps"])
    tr = track(actor, s.face, s.mesh_landmarks, meta["focal"])
    return (tr, s.face, s.blink), {"found": int(tr.found.sum()), "frames": len(tr.found), "landmark_error": round(tr.error, 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subject", type=Path)
    ap.add_argument("video", type=Path, metavar="VIDEO_DIR")
    ap.add_argument("out", type=Path)
    ap.add_argument("--name", help="the clip's name (default: OUT's)")
    ap.add_argument("--no-face", action="store_true", help="leave the face still")
    ap.add_argument("--web", type=Path)
    ap.add_argument("--work", type=Path, help="keep the working files here")
    a = ap.parse_args()
    report, t00 = {"stages": {}}, time.time()

    def stage(name, fn):
        t = time.time()
        print(f"animate_subject: {name}", flush=True)
        out = fn()
        report["stages"][name] = round(time.time() - t, 1)
        return out

    with tempfile.TemporaryDirectory(prefix="b2c_animate_") as tmp:
        work = (a.work or Path(tmp)).resolve()
        meta = json.loads((a.video / "video.json").read_text())
        s = stage("subject", lambda: rigged.load(a.subject, work / "subject"))
        report["subject"], face = {"face": s.face is not None}, None
        if s.face is not None and not a.no_face:
            try:
                face, report["face"] = stage("face", lambda: face_track(s, a.video, work, meta))
            except Exception as e:   # noqa: BLE001: a turned or hidden face: the body's motion is still worth having
                report["face"] = {"error": f"{type(e).__name__}: {e}"[-400:]}
                print(f"animate_subject: the face could not be followed, going on without: {e}", flush=True)
        from b2crig.export import gltf
        from b2crig.motion import video as V
        m = stage("motion", lambda: V.solve(s.body, np.load(a.video / "video_fit.npz"), meta["focal"], meta["fps"], face))
        np.savez(work / "motion.npz", **m.save_fields())
        a.out.parent.mkdir(parents=True, exist_ok=True)
        name = a.name or a.out.name.removesuffix(".glb").removesuffix(".clip")
        report["clip"] = stage("clip", lambda: gltf.clip(a.subject, s, work / "motion.npz", name, a.out))
        if a.web:
            from b2cgltf import web
            report["web"] = stage("web", lambda: web.clip(a.out, a.web))
    report["frames"], report["seconds"] = len(m), round(time.time() - t00, 1)
    print(json.dumps(report, default=str), flush=True)


if __name__ == "__main__":
    main()
