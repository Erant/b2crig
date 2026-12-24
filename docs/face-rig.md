# Face rig: expressions, eyes and a mouth for a trained splat

A delivered splat has a painted-on face: splats span the closed lips, nothing is behind them, and the eyes are part of
the skin. `b2crig/face/` turns it into one that MHR's 72 expression values, a blink and a gaze can move, without a
diffusion pass and by default without a single extra splat.

## Use

    .venv/bin/python tools/face_rig.py   SUBJECT FACE_DIR [--extra 0.05] [--check]
    .venv/bin/python tools/face_drive.py FACE_DIR VIDEO [--name NAME] [--focal PX] [--fps 16]

`SUBJECT` is b2crunner's `ply/scene.glb` or a `work/<subject>` directory. Use `FACE_DIR/face.ply`; what else is in there
is listed in `b2crig/face/workspace.py`. From Python: `FaceDir.open`, `FaceRig.load`, then `rig.layers()` and
`rig.pose(posed, gaze, hair_fps)` give the cage for any MHR pose, body included. Render it with
`workspace.render(..., binding=d.binding)`: without `binding.alt` the armpits tear when the arms go up.

A subject rigged with `tools/rig_subject.py --face` carries its face rig in its subject file (b2cgltf SPEC 5.4):
`b2crig.rigged.load(SUBJECT.glb, work).face` is the same rig, without a face directory.

MediaPipe runs in another interpreter when b2crig's own has none:

| Variable | Default |
|---|---|
| `B2C_MEDIAPIPE_PYTHON` | this interpreter, else `~/Projects/b2crunner/.venv/bin/python` (needs mediapipe, OpenCV, pyrender) |
| `B2C_FACE_LANDMARKER` | `~/.cache/b2crig/face_landmarker.task`, downloaded once |

## How

1. **register**: MediaPipe finds the same landmarks on renders of the splat and of the MHR body; the 3D differences move
   MHR's face onto the splat, rigidly, then as a smooth warp, then inside the splat's own outline.
2. **rig**: the mesh's cheeks and brow, up to 14 mm in front of the splat's visible skin, are moved back onto it; else
   that skin counts as the inside of the head and creases when the face moves. The cage's face layer is split at the lips; eyeballs, and ICT-FaceKit's teeth, gums and socket, get layers.
3. **surgery**: splats that span the lips or an eye's contour are cut in two (truncated-Gaussian moments).
4. **seeds**, **mouth**: small opaque splats replace the lips, lids and eyeballs and fill the mouth.
5. **refit**: deep splats that would show through the openings go; opacity and colour are refitted to the delivered
   splat's own renders with the geometry frozen. This is `dense.ply`, about 50 % more splats.
6. **blink**: how far this subject's lids must be driven until the eyeballs are gone.
7. **budget**: the seeds are merged (`b2ctrain lod-merge`) and trained with the head's own splats at a fixed count, on
   neutral views of the delivered splat and expression views of the dense one. This is `face.ply`.
8. **finish** (`face/finish.py`): the whole splat made fit for a moving body, see below.

Merging without step 7's training is 15 dB worse in the mouth. Below 200 px of face height the budgeted face is closer to
a downsampled large render than the dense one, whose small splats alias.

## In a rigged subject

`tools/rig_subject.py --face` (b2crunner's Rig face setting) runs it on the splat the pose containment fine-tune made and
puts the result in the subject file: the face's layers join the cage, skinned with the head, and a clip's residual
carries jaw, lips, lids and gaze. The clip opens with the face at work. When no face can be rigged, the body's rig goes
out alone.

The order matters. crew-brazil, 32 poses no training saw:

| | Leak outside the posed silhouette, px per view | Mouth, unseen expressions, 200 px, dB | Body at rest, dB |
|---|---|---|---|
| Face only | 46.5 | 39.9 | 37.8 |
| Fine-tune, then face (used) | 1.3 | 40.3 | 36.1 |
| Both in one training | 2.0 | 37.2 | 28.0 |
| Face, then fine-tune | 1.2 | 35.4, a hole for teeth | 36.1 |

The fine-tune never sees an open mouth and wears it down. The LOD levels are fine-tuned after the face exists, so each
gets a short training of its head on expression views at the end (`budget.restore_head`): 38-40 dB against the full
splat, talking, smiling and blinking.

## Poses the capture never showed

A driven body uncovers what the capture's pose hid. `finish` uses these modules on the face rig's splat;
`tools/rig_subject.py` uses the same ones through `tools/tidy_splat.py`, and puts the result in the subject file.

- `rig/recolour.py`: a splat no view settled (unseen, stained by a neighbour, under the hair, inside the mouth, behind the
  arm) takes a colour seen nearby on the same Sapiens2 tag. No colour or garment is named.
- `rig/armpit.py`: in an A pose the arm and the flank nearly touch, and the nearest cage face is often the other one's. Each
  splat gets a side: from the tags where they tell, from distance, the sleeve's and the flank's own colours and its
  neighbours where they do not (a vest, a shirt and its sleeves are all Upper Clothing). It then follows the nearest face
  of that side which does not stretch when the arms go up.
- `rig/hair.py`: hair and headwear share a shell that hangs from the head (face rig only).

Against the splat before it, the rest pose changes by 38-42 dB on four clothed subjects and 35 dB on one with long
loose hair, whose hidden strands were the worst.

The tracker holds expressions to one side, few at a time and even left to right. Each step is solved within those bounds:
clamping afterwards let landmarks move up to 13 mm for a rounding error in the input.

## Measured

Before step 8 and the tracker's bounds were added:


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
- One garment for sleeve and flank leaves the armpit to distance alone, and faint streaks can remain. What no view saw is
  a plausible colour, not detail. Smiles come out smaller than the actor's.
- Body and face from one video: docs/video-motion.md. `tools/retarget_video.py` (body only) holds the expression constant.

`b2crig/face/assets/ict_mouth.npz` holds the neutral and jawOpen meshes of ICT-FaceKit (MIT,
`assets/ICT-FaceKit_LICENSE`).
