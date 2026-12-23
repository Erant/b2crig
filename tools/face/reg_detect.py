"""MediaPipe on the splat renders and on matching renders of the MHR mesh; triangulate both. b2crunner venv."""
import os,sys,json,numpy as np,cv2; os.environ['PYOPENGL_PLATFORM']='egl'; sys.path.insert(0,os.environ.get('B2CRUNNER',os.path.expanduser('~/Projects/b2crunner')))
from pipeline.steps.head_fit import MapFaceToMeshStep as M
import mediapipe as mp; from mediapipe.tasks import python; from mediapipe.tasks.python import vision
E=__import__('os').environ['FE']; J=json.load(open(E+'/reg/cams.json')); d=np.load(E+'/reg/mesh.npz')
o=vision.FaceLandmarkerOptions(base_options=python.BaseOptions(model_asset_path=__import__('landmarker').model()),num_faces=1,min_face_detection_confidence=.3,min_face_presence_confidence=.3)
L=vision.FaceLandmarker.create_from_options(o); GL=np.diag([1.,-1,-1]); os.makedirs(E+'/reg/meshr',exist_ok=True)
def det(im):
    r=L.detect(mp.Image(image_format=mp.ImageFormat.SRGB,data=np.ascontiguousarray(im)))
    return np.array([[p.x*im.shape[1],p.y*im.shape[0]] for p in r.face_landmarks[0]]) if r.face_landmarks else None
out={'splat':[],'mesh':[]}; Ps=[]
for c in J['cameras']:
    R=np.array(c['rotation'])@GL; t=np.array(c['position']); Rw=R.T; K=np.array([[c['fx'],0,c['cx']],[0,c['fy'],c['cy']],[0,0,1]]); Ps.append(K@np.c_[Rw,-Rw@t])
    a=cv2.imread(f"{E}/reg/splat/{c['name']}.png",cv2.IMREAD_UNCHANGED); rgb=a[:,:,:3][:,:,::-1]
    if a.shape[2]==4: al=a[:,:,3:]/255.; rgb=(rgb*al+128*(1-al)).astype(np.uint8)
    m,_=M._render((d['V']-t)@Rw.T,d['F'],c['fx'],c['cx'],c['cy'],J['width'],J['height']); cv2.imwrite(f"{E}/reg/meshr/{c['name']}.png",m[:,:,::-1])
    out['splat'].append(det(rgb)); out['mesh'].append(det(m))
P=np.stack(Ps)
def tri(D):
    ok=[i for i,x in enumerate(D) if x is not None]; X=[]; err=[]
    for k in range(478):
        w=np.ones(len(ok))
        for _ in range(8):
            A=[]
            for wi,i in zip(w,ok):
                u,v=D[i][k]; A+= [wi*(u*P[i][2]-P[i][0]),wi*(v*P[i][2]-P[i][1])]
            x=np.linalg.svd(np.array(A))[2][-1]; x=x/x[3]; q=np.array([P[i]@x for i in ok]); e=np.linalg.norm(q[:,:2]/q[:,2:]-np.array([D[i][k] for i in ok]),axis=1); w=1/np.maximum(e,1.)
        X.append(x[:3]); err.append(np.median(e))
    return np.array(X),np.array(err),len(ok)
r={}
for n in out:
    r[n],r[n+'_err'],c=tri(out[n]); print(n,'views',c,'median reproj px',np.median(r[n+'_err']).round(2),'p90',np.quantile(r[n+'_err'],.9).round(2))
np.savez(E+'/reg/lm.npz',**r); D=1e3*(r['splat']-r['mesh'])
for n,k in {'innerlip up':13,'innerlip low':14,'corner R':78,'corner L':308,'lid R up':159,'lid R low':145,'lid L up':386,'lid L low':374,'nose tip':1,'chin':152,'brow':105,'irisR':468,'irisL':473}.items(): print(n,D[k].round(1),r['splat'][k].round(4))
