"""Face rig: expressions, eyes and a mouth interior for a trained splat, without a diffusion pass.

    register   MediaPipe landmarks on renders of the splat and of the MHR body (detect), triangulated
    rig        MHR's face registered to the splat, split at the lips; eyeballs; ICT-FaceKit mouth: the cage and its posing
    surgery    the delivered splats cut along the lips and the eye contours
    seeds      small opaque splats anchored on the lips, lids and eyeballs
    mouth      teeth, gums, tongue and socket splats
    refit      colour and opacity against the splat's own renders, geometry frozen: the dense face
    blink      the blink amplitude that shuts this subject's eyes
    budget     the dense face distilled to a fixed splat count: the deliverable
    track      a video's landmarks -> MHR expression, blink, gaze and head pose
    drive      the rigged face posed by a track
    evaluate   the checks

tools/face_rig.py and tools/face_drive.py are the entry points; docs in docs/face-rig.md.
"""
