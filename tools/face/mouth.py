"""mouth.py TAG: recolour the hidden inner lip, add the ICT teeth / gums / tongue / socket. refit.ply -> final.ply"""
from cage import *
import os
tag=sys.argv[1]; O=E/tag; body=MHRBody(S/'mhr.npz'); c=Cage(O,body); ow=pickle.load(open(O/'own.pkl','rb')); f=load_fields(O/'seeded.ply'); rng=np.random.default_rng(1)
sc=np.mean(list(ow['sclera'].values()),0); lip=ow['lipcol']; print('sclera',sc.round(2),'lip',lip.round(2)); own={o[0]:o for o in c.own}
seed=lambda P,V,F,sp,keep:(lambda n:(lambda fi,r1,r2:(np.einsum('nk,nkj->nj',np.stack([1-np.sqrt(r1),np.sqrt(r1)*(1-r2),np.sqrt(r1)*r2],1),V[F[fi]]),fi))(np.repeat(np.arange(len(F)),n),*rng.random((2,n.sum()))))(rng.poisson(np.where(keep,.5*np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]),axis=1),0)/sp**2))
def mk(P,n,sp,rgb,lb,op=.98):
    N=len(P); g={k:np.zeros(N,v.dtype) for k,v in f.items()}; a=np.cross(n,[.1,1.,.05]); a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-9); q=Ro.from_matrix(np.stack([a,np.cross(n,a),n],2)).as_quat()[:,[3,0,1,2]]
    for i,k in enumerate('xyz'): g[k]=P[:,i].astype(np.float32)
    for i in range(4): g[f'rot_{i}']=q[:,i].astype(np.float32)
    for i,s_ in enumerate((.75*sp,.75*sp,.08e-3)): g[f'scale_{i}'][:]=np.log(s_)
    for i in range(3): g[f'f_dc_{i}']=((np.clip(rgb[:,i],0,1)-.5)/C0).astype(np.float32)
    g['opacity'][:]=np.log(op/(1-op)); g['seg_label'][:]=lb; g['seg_conf'][:]=1; g['fz'][:]=1; g['an'][:]=1; return g
lipz=lambda P:np.interp(P[:,0],c.seam[:,0],c.seam[:,2])
_n=vnorm(c.VR,c.F); _fr=np.nonzero((np.linalg.norm(c.VR-c.mc,axis=1)<.07)&(_n[:,2]>.1))[0]; _t=cKDTree(c.VR[_fr][:,:2])
def surf(P): d,i=_t.query(P[:,:2],k=5); w=1/(d+5e-4)**2; return (c.VR[_fr][i][:,:,2]*w).sum(1)/w.sum(1)
def part(nm,sp,col,lb,dmax,shade,ao):
    V,F,u=c.parts[nm]; n=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]); n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12); fc=V[F].mean(1); d=lipz(fc)-fc[:,2]; P,fi=sample(V,F,np.where((d<dmax)&((n[:,2]>-.15)|('teeth' not in nm)),.5*np.linalg.norm(np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]]),axis=1),0),sp); vn=vnorm(V,F); 
    w=np.linalg.norm(P[:,None]-V[F[fi]],axis=2); w=1/(w+1e-5); nn=np.einsum('nk,nkj->nj',w/w.sum(1,keepdims=True),vn[F[fi]]); nn/=np.maximum(np.linalg.norm(nn,axis=1,keepdims=True),1e-9)
    k=surf(P)-P[:,2]>.0028; P,fi,nn=P[k],fi[k],nn[k]; d=lipz(P)-P[:,2]; L=shade[0]+shade[1]*np.clip(nn@np.array([0,.25,.97]),0,1); A=np.exp(-np.maximum(d-ao[0],0)/ao[1]); print(nm,len(P)); return mk(P,n[fi],sp,np.asarray(col)[None]*(L*A)[:,None],lb)
tooth=np.clip(sc*1.42*np.array([1.,.98,.92]),0,.92); gum=lip*np.array([.95,.85,.85])
new=[part('teeth_up',.45e-3,tooth,27,.032,(.35,.65),(.008,.022)),part('teeth_lo',.45e-3,tooth*.92,26,.032,(.35,.65),(.009,.020)),part('gum_up',.8e-3,gum*np.array([.85,.7,.7]),27,.05,(.55,.35),(.005,.013)),part('gum_lo',.8e-3,gum,26,.05,(.45,.5),(.006,.022)),part('socket',1.2e-3,lip*np.array([.62,.32,.30]),28,.095,(.6,.4),(.003,.011))]
g=cat([f]+new); write_ply(O/'full.ply',g); print('splats',len(f['x']),'+ mouth',len(g['x'])-len(f['x']))
