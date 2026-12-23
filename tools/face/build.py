"""Splat surgery + layers -> E/<tag>. Usage: build.py TAG"""
from facerig import *
import pickle
tag=sys.argv[1]; O=E/tag; O.mkdir(exist_ok=True); body=MHRBody(S/'mhr.npz'); r=Rig(body).ict().topology(); f=load_fields(W/'run/ply/scene.ply'); n0=len(f['x'])
f['seg_label']=np.rint(f['seg_label']); face=lambda f:np.isin(f['seg_label'],(3,24,25,26,27,28))
# 1. lips: cut along the seam curve
X,C,o=get(f); sz=np.sqrt(np.einsum('nii->n',C)); yc=r.ycurve(X[:,0]); zf=np.interp(X[:,0],r.seam[:,0],r.seam[:,2])
inm=face(f)&(X[:,0]>r.x0-.002)&(X[:,0]<r.x1+.002)&(X[:,2]-zf<.03)&(X[:,2]-zf>-.11)
# interior junk: behind the lips' surface, in the mouth's opening
junk=inm&(np.abs(X[:,1]-yc)<.014)&(X[:,2]<zf-.009); print('interior splats dropped',junk.sum(),'opacity p50',np.median(o[junk]).round(3)); f=take(f,~junk); X,C,o,inm=X[~junk],C[~junk],o[~junk],inm[~junk]
yc=r.ycurve(X[:,0]); sy=np.sqrt(C[:,1,1]); idx=np.nonzero(inm&(np.abs(X[:,1]-yc)<2.5*sy))[0]
sl=np.gradient(r.seam[:,1],r.seam[:,0]); m=np.interp(X[idx,0],r.seam[:,0],sl); N=np.stack([-m,np.ones(len(m)),np.zeros(len(m))],1); N/=np.linalg.norm(N,axis=1,keepdims=True)
P=np.stack([X[idx,0],yc[idx],X[idx,2]],1); f=cut(f,idx,P,N); side=f.pop('_side'); X,C,o=get(f); print('lip cut',len(idx),'->',(side!=0).sum())
# deep splats beyond the mouth's corners must not reach across the opening
f['_s']=side
for xc,sg in ((r.x0-.001,-1.),(r.x1+.001,1.)):
    X,C,o=get(f); sx=np.sqrt(C[:,0,0]); zf=np.interp(X[:,0],r.seam[:,0],r.seam[:,2]); k=np.nonzero(face(f)&(sg*(X[:,0]-xc)>0)&(sg*(X[:,0]-xc)<2.5*sx)&(np.abs(X[:,1]-r.mc[1])<.035)&(X[:,2]-zf<-.003)&(X[:,2]-zf>-.11))[0]
    P=X[k].copy(); P[:,0]=xc; N=np.tile([sg,0,0],(len(k),1)); f=cut(f,k,P,N); q=f.pop('_side'); drop_=(q!=0)&(q!=1.); f=take(f,~drop_); print('corner trim',len(k))
side=f.pop('_s'); X,C,o=get(f)
reg=face(f)&(np.linalg.norm(X-r.mc,axis=1)<.043)&(X[:,2]>r.mc[2]-.035); up=np.where(side!=0,side>0,X[:,1]>r.ycurve(X[:,0])); f['seg_label'][reg]=np.where(up[reg],25,24); f['seg_conf'][reg]=1.
# 2. eyes
for k,c in (('r',29),('l',30)):
    X,C,o=get(f); p=r.lm[EYE[k]]; Pp,Np,d=polyplane(X[:,:2],p[:,:2]); ins=inpoly(X[:,:2],p[:,:2]); sd=np.sqrt(np.einsum('ni,nij,nj->n',Np,C[:,:2,:2],Np)); front=face(f)&(np.abs(X[:,2]-p[:,2].mean())<.022)
    idx=np.nonzero(front&(d<2.5*sd)&(d<.02))[0]; f=cut(f,idx,np.c_[Pp[idx],X[idx,2]],np.c_[Np[idx],np.zeros(len(idx))]); side=f.pop('_side'); X,C,o=get(f)
    ins=inpoly(X[:,:2],p[:,:2]); ins=np.where(side!=0,side<0,ins)&face(f)&(np.abs(X[:,2]-p[:,2].mean())<.022); f['seg_label'][ins]=c; f['seg_conf'][ins]=1.; print('eye',k,'cut',len(idx),'eyeball splats',ins.sum())
print('splats',n0,'->',len(f['x']))
pickle.dump({k:v for k,v in r.__dict__.items() if k!='body'},open(O/'rig.pkl','wb')); write_ply(O/'surgery.ply',f)
