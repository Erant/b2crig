"""The conventions the face rig is built on: landmark numbers, MHR expression dimensions, ICT-FaceKit ranges, labels."""
from __future__ import annotations

from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
SIDES = ("r", "l")   # the subject's own right and left

# --- splat labels (Sapiens2 uses 0..28; 24..28 are its lip / teeth / tongue classes, which the rig redefines) ---
HAIR, UPPER_CLOTHING, FACE = 4, 23, 3
HEAD_RIGID = 0
LIP_LOWER, LIP_UPPER, MOUTH_LOWER, MOUTH_UPPER, SOCKET = 24, 25, 26, 27, 28
EYE_LABEL = {"r": 29, "l": 30}
LID = 31
N_LABELS = 32
FACE_LABELS = (FACE, 24, 25, 26, 27, 28)   # what the delivered splat calls face

# --- MediaPipe's 478 landmarks ---
N_MESH_LANDMARKS = 468   # the rest are the irises
NOSE_TIP, FOREHEAD, CHIN, LIP_TOP, LIP_BOTTOM, LID_TOP_R = 1, 10, 152, 13, 14, 159
IRIS = {"r": 468, "l": 473}
EYE_CONTOUR = {
    "r": [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
    "l": [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]}
INNER_LIP_UPPER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308]
INNER_LIP_LOWER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308]
UPPER_LIP = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291] + INNER_LIP_UPPER
LOWER_LIP = [146, 91, 181, 84, 17, 314, 405, 321, 375] + INNER_LIP_LOWER[1:-1]
LIP_PAIRS = [(13, 14), (82, 87), (312, 317), (81, 178), (311, 402), (80, 88), (310, 318)]   # upper, lower: they meet

# --- MHR expression dimensions ---
N_EXPR = 72
JAW, SMILE, GRIN, PUCKER, BROW, BLINK = 24, (32, 33), (70, 71), (56, 57), (0, 1), (12, 13)
SEAM_LOWER_VERTEX = 2743   # MHR vertex on the lower lip at the centre of the seam

# --- ICT-FaceKit: vertex ranges [from, to) of the parts used, its 68-point landmarks, and their MediaPipe twins ---
ICT_SOCKET, ICT_GUMS, ICT_TEETH_UPPER, ICT_TEETH_LOWER = (11248, 13294), (14062, 17039), (17039, 19247), (19247, 21451)
ICT_LANDMARKS = [
    1225, 1888, 1052, 367, 1719, 1722, 2199, 1447, 966, 3661, 4390, 3927, 3924, 2608, 3272, 4088, 3443, 268, 493, 1914,
    2044, 1401, 3615, 4240, 4114, 2734, 2509, 978, 4527, 4942, 4857, 1140, 2075, 1147, 4269, 3360, 1507, 1542, 1537,
    1528, 1518, 1511, 3742, 3751, 3756, 3721, 3725, 3732, 5708, 5695, 2081, 0, 4275, 6200, 6213, 6346, 6461, 5518, 5957,
    5841, 5702, 5711, 5533, 6216, 6207, 6470, 5517, 5966]
ICT_TO_MEDIAPIPE = {
    36: 33, 37: 160, 38: 158, 39: 133, 40: 153, 41: 144, 42: 362, 43: 385, 44: 387, 45: 263, 46: 373, 47: 380, 27: 168,
    30: 1, 33: 2, 48: 61, 51: 0, 54: 291, 57: 17, 60: 78, 62: 13, 64: 308, 66: 14, 8: 152}
ICT_FIRST_MOUTH_LANDMARK = 48


def load_ict() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ICT-FaceKit's neutral vertices, jawOpen vertices and triangles (MIT, assets/ICT-FaceKit_LICENSE)."""
    d = np.load(ASSETS / "ict_mouth.npz")
    return d["neutral"].astype(float), d["jaw_open"].astype(float), d["faces"]
