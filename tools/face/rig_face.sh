#!/bin/bash
# rig_face.sh RUN_DIR FACE_DIR [EXTRA_PCT=0] : face rig + mouth for a b2crunner run (ply/scene.ply, debug/body_refit/mesh_refit.ply)
#   -> FACE_DIR/a/final.ply (dense teacher), FACE_DIR/a/slim_<pct>.ply (the one to use), FACE_DIR/a/sheet.png
set -euo pipefail
T=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$T/../.." && pwd); export RUN=$(realpath "$1"); mkdir -p "$2"; export FE=$(realpath "$2"); PCT=${3:-0}
PY="$ROOT/.venv/bin/python -W ignore"; MP="${B2CRUNNER_PYTHON:-$HOME/Projects/b2crunner/.venv/bin/python} -W ignore"; O=$FE/a; cd "$ROOT"
q() { grep -v "^Loaded\|^Cage\|^Rendered\|WARN" || true; }
mkdir -p "$FE"/{work/run/ply,work/subject/cages,reg,base,a}; rm -f "$O/own.pkl" "$FE"/reg/hull/v*.png
[ -e "$FE/work/run/ply/scene.ply" ] || ln -s "$RUN/ply/scene.ply" "$FE/work/run/ply/scene.ply"
[ -e "$FE/work/subject/mhr.npz" ] || $PY $T/fit_mhr.py | tail -2          # MHR parameters from the refit body mesh
$PY tools/build_layers.py "$FE/work/subject" | tail -4
$PY $T/reg_render.py | q; $MP $T/reg_detect.py 2>/dev/null | grep views   # landmarks on splat + mesh renders
$PY $T/baseline.py | q                                                    # the rig without this, for comparison
$PY $T/build.py a | grep -E "hull|after|rigid"                            # registration, lip / lid cuts
$PY $T/seed.py a | q; $PY $T/mouth.py a | q                               # anchored lips, lids, eyeballs; teeth, gums, socket
SRC=full.ply $PY $T/refit.py a 6000 | q                                   # colour / opacity against the splat's own renders
$PY $T/blink.py a | q; $PY $T/show.py a final.ply | q
$PY $T/slim.py a $PCT | q                                                 # fixed-count fit over posed expressions
