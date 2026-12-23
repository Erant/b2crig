#!/bin/bash
# drive_face.sh VIDEO|FRAMES_DIR NAME FACE_DIR [FOCAL_PX] [SPLAT=slim_0.ply] : drive a rigged face from a video -> FACE_DIR/a/drive_NAME/r
#   (frame folders: FPS=16 in the environment)
set -euo pipefail
T=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$T/../.." && pwd); SRC=$(realpath "$1"); N=$2; export FE=$(realpath "$3"); mkdir -p "$FE/drive"
PY="$ROOT/.venv/bin/python -W ignore"; MP="${B2CRUNNER_PYTHON:-$HOME/Projects/b2crunner/.venv/bin/python} -W ignore"; cd "$ROOT"
$MP $T/vdetect.py "$SRC" "$FE/drive/${N}_det.npz" ${FPS:-16} 2>/dev/null
$PY $T/vtrack.py "$FE/drive/${N}_det.npz" "$FE/drive/$N.npz" ${4:-} | tail -1
$PY $T/drive.py "$FE/drive/$N.npz" "$N" "${5:-slim_0.ply}" | grep driven; $MP $T/drivecmp.py "$N" 2>/dev/null
