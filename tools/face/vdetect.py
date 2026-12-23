"""vdetect.py FRAMES_DIR|VIDEO OUT.npz : MediaPipe landmarks + blendshapes per frame (b2crunner venv, CPU)"""
import sys,glob,os,numpy as np,cv2,mediapipe as mp; from mediapipe.tasks import python; from mediapipe.tasks.python import vision
src,out=sys.argv[1:3]
if os.path.isdir(src): it=(cv2.imread(f)[:,:,:3] for f in sorted(glob.glob(src+'/*.png'))); fps=float(sys.argv[3]) if len(sys.argv)>3 else 16.
else:
    cap=cv2.VideoCapture(src); fps=cap.get(5); it=iter(lambda:cap.read()[1],None)
L=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=__import__('landmarker').model()),num_faces=1,output_face_blendshapes=True,min_face_detection_confidence=.3,min_face_presence_confidence=.3)); P,Bs,ok=[],[],[]
for im in it:
    h,w=im.shape[:2]; r=L.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(im[:,:,::-1]))); g=bool(r.face_landmarks); ok.append(g)
    P.append([[p.x*w,p.y*h] for p in r.face_landmarks[0]] if g else np.zeros((478,2))); names=[b.category_name for b in r.face_blendshapes[0]] if g else None; N=names or globals().get('N'); Bs.append([b.score for b in r.face_blendshapes[0]] if g else np.zeros(52))
np.savez(out,lm=np.array(P,np.float32),bs=np.array(Bs,np.float32),ok=np.array(ok),names=N,wh=(w,h),fps=fps); print('frames',len(ok),'face found',sum(ok),'fps',fps)
