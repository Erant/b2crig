# Face rig: expressions, eyes and a mouth for a trained splat

Takes a finished b2crunner splat, registers MHR's face to it, separates the lips and eyelids, adds a generic mouth
interior (ICT-FaceKit teeth, gums, socket) and rigid eyeballs, and drives the result from MHR's 72 expression values or
from a video. No diffusion pass. By default the splat count does not grow.

## Use

    tools/face/rig_face.sh   RUN_DIR FACE_DIR [EXTRA_PCT=0]
    tools/face/drive_face.sh VIDEO|FRAMES_DIR NAME FACE_DIR [FOCAL_PX] [SPLAT=slim_0.ply]

`rig_face.sh` (about 2.5 min on a 4070 Ti) reads `ply/scene.ply` and `debug/body_refit/mesh_refit.ply` from the run.
Use `a/slim_<pct>.ply`; `a/final.ply` is the dense teacher, about 50 % more splats. `drive_face.sh` renders to
`a/drive_NAME/r` and prints how well the face follows the actor. Set `FPS` for frame folders (default 16).

| Environment | Default |
|---|---|
| `B2CRUNNER`, `B2CRUNNER_PYTHON` | `~/Projects/b2crunner` and its `.venv` (MediaPipe runs there) |
| `MHR_TEMPLATE` | `work/416580/mhr.npz`: any subject's `mhr.npz`, for topology and skinning |
| `HF_HUB_CACHE` | where `mhr_model.pt` (sam-3d-body-dinov3) is found |
| `FACE_LANDMARKER` | `~/.cache/b2crig/face_landmarker.task`, downloaded once |

## Steps

1. `fit_mhr`, `reg_render`, `reg_detect`: MHR parameters; MediaPipe landmarks on splat and mesh renders.
2. `build` (`facerig`, `cage`): rigid head alignment, RBF warp, silhouette pull; cage layers cut at lips and lids.
3. `seed`, `mouth`: small opaque splats anchored on the lip, lid and eyeball triangles; teeth, gums, socket.
4. `refit`: opacity and colour against the splat's own renders, geometry frozen. `blink`: amplitude that shuts the eye.
5. `slim`: lod-merge to the budget, then a fixed-count `b2ctrain --cage` fit on posed expressions of the dense teacher
   plus neutral views of the delivered splat. Only the head is trained.
6. `vdetect`, `vtrack`, `drive`: landmarks to expression, blink, sideways gaze and head pose. One identity offset per clip.

Checks: `slimcheck` (rest pose, small sizes), `clip` + `readback` (commanded against detected), `drivecmp`, `show`, `hi`.

## Measured (two subjects)

- +0 %: mouth area 38 / 41 dB against the teacher at 400 px on unseen expressions; merging without the fit gives 23 dB
  on the first subject. At 100 and 200 px it beats the teacher, which aliases.
- Same character, known expressions: r 0.92 jaw, 0.93 smile, 0.97 blink, 0.92 sideways gaze.
- Another character, two generated clips: lip opening r 0.86-0.96.

## Limits

- Brows track poorly (r 0.37); vertical gaze does not work and is off; lip rounding is weak across characters.
- The actor's face is lost beyond about 40 degrees of yaw. Small faces and real footage are untested.
- Face only: `tools/retarget_video.py` still holds `expr` constant, so body and face are not driven together yet.
- The mouth interior is generic. Nothing is exported to glTF yet.

`assets/ict_mouth.npz` holds the neutral and jawOpen meshes of ICT-FaceKit (MIT, `assets/ICT-FaceKit_LICENSE`).
