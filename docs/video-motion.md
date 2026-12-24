# A video's motion on a rigged subject

    .venv/bin/python tools/animate_subject.py SUBJECT.glb VIDEO_DIR OUT.clip.glb [--no-face] [--web OUT.clip.zip]

`VIDEO_DIR` is what was seen in the video: `frames/*.png`, `video_fit.npz` (SAM-3D-Body on every frame) and
`video.json` {fps, focal, width, height}. b2crunner's `animate` workflow (its Animate tab) makes it and runs this.

## What it needs of the subject

The subject file, nothing else (`b2crig/rigged.py`). The body and the cage are in it, and so are the face's registration,
seam, eyes and jaw weights (`B2CRIG_face`) and the hair shell's settings (`B2CRIG_hair`; b2cgltf SPEC 5.4, 5.5).
`export/gltf.rig` writes both sections. Files without them:

- No rigged face: nothing is missing (all 57 rigged runs of autumn 2026).
- A rigged face: refused. Rig the subject again, or add the sections from its work directory with
  `tools/export_gltf.py face work/<s> --subject RIGGED.glb`; its clips still fit.

A clip made from the file matches one made from the work directory: body 0.015 mm, face 0.16 mm at most. The hair's
simulation amplifies the GPU's rounding, so its tips differ by centimetres in a few frames, as they do between two runs
from the same source.

## How

`b2crig/motion/video.py`, whose docstring lists the steps. The face: `face/detect.py follow` finds a small face in a
full-body video with the body fits' help, then the tracker and `face/drive.py` as in docs/face-rig.md. When no face can
be followed the body is animated alone and the report's `face.error` says why.

The floor is a plane through the lowest points of the feet, held near the subject's own upright (`LEAN_PRIOR`), because
feet that stay in one place do not say how the floor lies. On synthetic clips with the camera pitched 0-25 deg the
subject comes back 1-3 deg off upright; the plane through the feet alone was up to 37 deg off.

## Measured

The test clip: 351 frames, 1080x1920, a generated dance, on a crew subject.

- Joint angles match the experiment this was ported from to 0.17 deg RMS; the world differs by design (the floor).
- Head 8 deg off the face tracker -> 0.1. Joints 7.8 px off the video's -> 3.7 (median).
- Face found in 319 of 351 frames.
- 55 s with the 23 MB web form, 40 s without; the clip is 84 MB.

## Limits

- One person, a camera that does not move (its motion would become the subject's), feet on one flat floor.
- The lowest foot is within a few cm of the floor in most frames, but up to 11 cm under it in the worst 5 %.
- Clothes and hair follow the body; they do not swing.
- One video tried so far.
