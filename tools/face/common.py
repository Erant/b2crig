import os,sys,json,subprocess,numpy as np,torch,cv2
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from b2crig import b2ctrain as B, cameras as C
from b2crig.rig import layered
from b2crig.rig.mhr import MHRBody
from b2crig.model import data as D
# FE = the face work directory (rig_face.sh makes it): work/ (run + subject), reg/ (landmarks), base/, <tag>/
E=Path(os.environ['FE']); ASSETS=Path(__file__).resolve().parent/'assets'; W=E/'work'; S=W/'subject'
from b2crig.motion.procedural import FACE_DIMS
def face_target(body):
    v=body.verts_canon; return v[[2767,2751]].mean(0)-np.array([0,0,0.0])
# named test expressions: {dim: amp}
EXPR={'neutral':{},'jaw25':{24:.25},'jaw50':{24:.5},'jaw100':{24:1.},'smile':{32:.8,33:.8},'grin':{70:.8,71:.8},'pucker':{56:.8,57:.8},'blink':{12:1.08,13:1.08},'ee':{24:.2,70:.7,71:.7},'talk':{24:.35,32:.3,33:.3}}
def expr_batch(body,names):
    e=body.expr.repeat(len(names),1).clone()
    for i,n in enumerate(names):
        for d,a in EXPR[n].items(): e[i,d]+=a
    return e
def sheet(d,names,cols,out,scale=1.0,w=None):
    t=[]
    for n in names:
        im=cv2.imread(str(Path(d)/f'{n}.png'))[:,:,:3]
        if scale!=1: im=cv2.resize(im,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        cv2.putText(im,n,(6,18),0,.5,(255,255,255),2); cv2.putText(im,n,(6,18),0,.5,(0,0,0),1); t.append(im)
    while len(t)%cols: t.append(np.zeros_like(t[0]))
    cv2.imwrite(str(out),np.vstack([np.hstack(t[i:i+cols]) for i in range(0,len(t),cols)]))
