# Face rig: expressions, eyes and a mouth for a trained splat

A delivered splat has a painted-on face: splats span the closed lips, nothing is behind them, and the eyes are part of
the skin. `b2crig/face/` turns it into one that MHR's 72 expression values, a blink and a gaze can move, without a
diffusion pass and by default without a single extra splat.

## Use

    .venv/bin/python tools/face_rig.py   SUBJECT FACE_DIR [--extra 0.05] [--check]
    .venv/bin/python tools/face_drive.py FACE_DIR VIDEO [--name NAME] [--focal PX] [--fps 16]

`SUBJECT` is b2crunner's `ply/scene.glb` or a `work/<subject>` directory. Use `FACE_DIR/face.ply`; what else is in there
is listed in `b2crig/face/workspace.py`. From Python: `FaceDir.open`, `FaceRig.load`, then `rig.layers()` and
`rig.pose(posed, gaze)` give the cage for any MHR pose, body included.

MediaPipe runs in another interpreter when b2crig's own has none:

| Variable | Default |
|---|---|
| `B2C_MEDIAPIPE_PYTHON` | this interpreter, else `~/Projects/b2crunner/.venv/bin/python` (needs mediapipe, OpenCV, pyrender) |
| `B2C_FACE_LANDMARKER` | `~/.cache/b2crig/face_landmarker.task`, downloaded once |

## How

1. **register**: MediaPipe finds the same landmarks on renders of the splat and of the MHR body; the 3D differences move
   MHR's face onto the splat, rigidly, then as a smooth warp, then inside the splat's own outline.
2. **rig**: the cage's face layer is split at the lips; eyeballs, and ICT-FaceKit's teeth, gums and socket, get layers.
3. **surgery**: splats that span the lips or an eye's contour are cut in two (truncated-Gaussian moments).
4. **seeds**, **mouth**: small opaque splats replace the lips, lids and eyeballs and fill the mouth.
5. **refit**: deep splats that would show through the openings go; opacity and colour are refitted to the delivered
   splat's own renders with the geometry frozen. This is `dense.ply`, about 50 % more splats.
6. **blink**: how far this subject's lids must be driven until the eyeballs are gone.
7. **budget**: the seeds are merged (`b2ctrain lod-merge`) and trained with the head's own splats at a fixed count, on
   neutral views of the delivered splat and expression views of the dense one. This is `face.ply`.

Merging without step 7's training is 15 dB worse in the mouth. Below 200 px of face height the budgeted face is closer to
a downsampled large render than the dense one, whose small splats alias.

## Measured

`--check` prints these. Three subjects at the delivered count (`--extra 0`):

| | A | B | C |
|---|---|---|---|
| Rest pose against the delivered splat, front / sides / back, dB | 35.3 / 36.1 / 37.3 | 34.9 / 32.4 / 38.6 | 35.4 / 34.6 / 37.1 |
| Mouth against the dense face, unseen expressions, 200 px, dB | 38.1 | 40.3 | 39.1 |
| Tracker against known expressions, r: jaw | 0.93 | 0.83 | 0.89 |
| smile | 0.95 | 0.84 | 0.85 |
| pucker | 0.77 | 0.65 | 0.82 |
| blink | 0.97 | 0.98 | 0.99 |
| sideways gaze | 0.93 | 0.88 | 0.56 |

Driven by another person (two generated clips, A and B): lip opening r 0.92-0.96, mouth width 0.96-0.98, blink
0.90-0.96, sideways gaze 0.53-0.95, brows 0.38-0.71.

## Limits

- A thin dark crack can open along the jawline, seen from the side, when the jaw opens wide or the lips pucker.
- Brows track poorly, lip rounding is weak, and vertical gaze is not used.
- The detector loses the actor's face beyond about 40 degrees of yaw; those frames are interpolated.
- Untested: real footage (the clips were generated) and small faces, as in a full-body video.
- The teeth, gums and tongue are generic. The tongue does not move.
- Not connected yet: `tools/retarget_video.py` (body motion; it holds the expression constant) and the glTF export.
  b2crunner does not call the face rig.

`b2crig/face/assets/ict_mouth.npz` holds the neutral and jawOpen meshes of ICT-FaceKit (MIT,
`assets/ICT-FaceKit_LICENSE`).
