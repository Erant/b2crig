"""Drive a rigged face (tools/face_rig.py) from a video.

    .venv/bin/python tools/face_drive.py FACE_DIR VIDEO [--name NAME] [--focal PX] [--fps 16]

VIDEO is a file or a folder of PNG frames (--fps applies to those). Writes FACE_DIR/drive/NAME/: track.npz (expression,
blink, gaze and head pose per frame), face.b2ccage, cameras.json and frames/ as seen from the video's camera, and
prints how well the face follows the actor. The actor may be someone else. Limits: docs/face-rig.md.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from b2crig.face import detect, evaluate  # noqa: E402
from b2crig.face.drive import drive  # noqa: E402
from b2crig.face.rig import FaceRig  # noqa: E402
from b2crig.face.track import track  # noqa: E402
from b2crig.face.workspace import FaceDir  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("face", type=Path, metavar="FACE_DIR")
    ap.add_argument("video", type=Path)
    ap.add_argument("--name", help="default: the video's")
    ap.add_argument("--focal", type=float, help="the video's focal length in pixels (default: 1.2 x its longer side)")
    ap.add_argument("--fps", type=float, default=16.0)
    a = ap.parse_args()
    if not a.video.exists():
        ap.error(f"no {a.video}")
    d = FaceDir.open(a.face)
    rig = FaceRig.load(d, d.body())
    out = d.root / "drive" / (a.name or a.video.stem)
    out.mkdir(parents=True, exist_ok=True)
    detect.run("video", a.video.resolve(), out / "actor.npz", "--fps", a.fps)
    tr = track(out / "actor.npz", rig, np.load(d.landmarks)["mesh"], a.focal)
    drive(tr, rig, d, out)
    detect.run("video", out / "frames", out / "driven.npz", "--fps", tr.fps)
    print(json.dumps({"out": str(out), "frames": len(tr.found), "face_found": int(tr.found.sum()),
                      "landmark_error": round(tr.error, 4), "follow": evaluate.follow(out / "actor.npz", out / "driven.npz")}))


if __name__ == "__main__":
    main()
