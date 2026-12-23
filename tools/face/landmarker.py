"""MediaPipe's face landmark model, fetched once (runs in b2crunner's venv, which has mediapipe)."""
import os,urllib.request
from pathlib import Path
URL="https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
def model():
    p=Path(os.environ.get("FACE_LANDMARKER",Path.home()/".cache/b2crig/face_landmarker.task"))
    if not p.exists(): p.parent.mkdir(parents=True,exist_ok=True); t=p.with_suffix(".part"); urllib.request.urlretrieve(URL,t); t.rename(p)
    return str(p)
