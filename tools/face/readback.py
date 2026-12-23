"""MediaPipe reads the clip back: does the face do what was asked? b2crunner venv. readback.py TAG"""
import sys,numpy as np,cv2,mediapipe as mp; from mediapipe.tasks import python; from mediapipe.tasks.python import vision
E=__import__('os').environ['FE']; P=f'{E}/{sys.argv[1]}/clip'; z=np.load(P+'/cmd.npz'); A,g=z['A'],z['g']
L=vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=__import__('landmarker').model()),num_faces=1,output_face_blendshapes=True,min_face_detection_confidence=.3,min_face_presence_confidence=.3))
idx=np.arange(0,len(A),2)
for w in ('old','new'):
    R={}; miss=0; ok=[]
    for i in idx:
        r=L.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(cv2.imread(f'{P}/{w}/{i:04d}.png')[:,:,2::-1])))
        if not r.face_blendshapes: miss+=1; continue
        ok.append(i)
        for b in r.face_blendshapes[0]: R.setdefault(b.category_name,[]).append(b.score)
    ok=np.array(ok); R={k:np.array(v) for k,v in R.items()}; f=lambda k:(R[k+'Left']+R[k+'Right'])/2; co=lambda a,b:np.corrcoef(a,b)[0,1]
    bl=A[ok,12]>.88*A[:,12].max(); gz=(R['eyeLookOutLeft']+R['eyeLookInRight']-R['eyeLookInLeft']-R['eyeLookOutRight'])/2; calm=~(A[ok,12]>.05)
    print(f"{w}: missed {miss}/{len(idx)} | jawOpen r {co(A[ok,24],R['jawOpen']):.2f} max {R['jawOpen'].max():.2f} | smile r {co(A[ok,32],f('mouthSmile')):.2f} max {f('mouthSmile').max():.2f} | pucker r {co(A[ok,56],R['mouthPucker']):.2f} | blink shut {f('eyeBlink')[bl].mean():.2f} open {f('eyeBlink')[calm].mean():.2f} | gaze yaw r {co(g[ok,0],gz)[()]:.2f}")
