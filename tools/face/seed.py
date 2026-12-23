"""seed.py TAG: replace the splats of the lip and lid zones and the eyeballs by dense splats anchored on the rig's
surfaces (sampled where the surface is largest over the test expressions), then add the ICT mouth.
E/<tag>/surgery.ply -> seeded.ply (no mouth) and mouth.ply (the mouth's splats)"""
from cage import *
import os
tag=sys.argv[1]; O=E/tag; body=MHRBody(S/'mhr.npz'); c=Cage(O,body); f=load_fields(O/'surgery.ply'); rng=np.random.default_rng(0); EP=.24e-3; SP=float(os.environ.get('SP','.5'))*1e-3
ex=['jaw50','jaw100','grin','blink','ee']; posed=c.pose(body.pose(body.body0.expand(len(ex),-1),expr=expr_batch(body,ex))); nb=posed.shape[1]-sum(len(o[1]) for o in c.own); of={}; q=nb
for o in c.own: of[o[0]]=q; q+=len(o[1])
area=lambda V,F:.5*np.linalg.norm(np.cross(V[...,F[:,1],:]-V[...,F[:,0],:],V[...,F[:,2],:]-V[...,F[:,0],:]),axis=-1)
def frame(V,F,fi):
    a,b_,d=V[F[fi,0]],V[F[fi,1]],V[F[fi,2]]; n=np.cross(b_-a,d-a); n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12); u=(b_-a)/np.maximum(np.linalg.norm(b_-a,axis=1,keepdims=True),1e-12); return np.stack([u,np.cross(n,u),n],2)
def splats(P,R,s_t,s_n,rgb,op,label,like=f):
    n=len(P); g={k:np.zeros(n,v.dtype) for k,v in like.items()}
    for i,k in enumerate('xyz'): g[k]=P[:,i].astype(np.float32)
    q=Ro.from_matrix(R).as_quat()[:,[3,0,1,2]]
    for i in range(4): g[f'rot_{i}']=q[:,i].astype(np.float32)
    for i,s in enumerate((s_t,s_t,s_n)): g[f'scale_{i}']=np.log(np.broadcast_to(s,(n,))).astype(np.float32)
    for i in range(3): g[f'f_dc_{i}']=((rgb[:,i]-.5)/C0).astype(np.float32)
    o=np.broadcast_to(op,(n,)); g['opacity']=np.log(o/(1-o)).astype(np.float32); g['fz']=np.zeros(n,np.float32); g['seg_label'][:]=label; g['seg_conf'][:]=1; g['an']=np.ones(n,np.float32); return g
# front colour lookup
T=face_target(body)+np.array([0,.02,0]); K=C.Intrinsics(1400,1600,5000.,5000.,700.,800.); (R_,p_)=C.circular_orbit(T,.8,0,1,0,0.)[0]; C.write_cameras(O/'fc.json',K,[(R_,p_)],['front']); subprocess.run([str(B.B2CTRAIN),'render','--splat',str(W/'run/ply/scene.ply'),'--cameras',str(O/'fc.json'),'--output-dir',str(O/'fc'),'--background','.5,.5,.5'],check=True,capture_output=True)
im=cv2.imread(str(O/'fc/front.png'))[:,:,2::-1].astype(float)/255
def project(P): q=(P-p_)@np.asarray(R_); return np.stack([K.cx+K.fx*q[:,0]/-q[:,2],K.cy-K.fy*q[:,1]/-q[:,2]],1)
def look(P): u=np.rint(project(P)).astype(int); return im[np.clip(u[:,1],0,1599),np.clip(u[:,0],0,1399)]
own={o[0]:o for o in c.own}; new=[]
ell=lambda P,k=1.:((P[:,0]-c.mc[0])/(.036*k))**2+((P[:,1]-c.mc[1]+.001)/(.022*k))**2
for nm,lb in (('lip_lo',24),('lip_up',25)):
    _,V,F,*_=own[nm]; A=np.maximum(area(V,F),area(posed[:,of[nm]:of[nm]+len(V)].astype(float),F).max(0)); fc=V[F].mean(1); A=np.where((ell(fc)<1),A,0); P,fi=sample(V,F,A,SP); print(nm,len(P)); new.append(splats(P,frame(V,F,fi),.78*SP,.12e-3,look(P),.12+.81*np.clip((1.-ell(P))/.22,0,1),lb))
    h=np.abs(P[:,1]-c.ycurve(P[:,0])); hid=(np.interp(P[:,0],c.seam[:,0],c.seam[:,2])-P[:,2]>.0012)&(h<.0025)&(P[:,0]>c.x0+.0005)&(P[:,0]<c.x1-.0005); q=P[hid].copy(); q[:,1]=c.ycurve(q[:,0])+(1 if lb==25 else -1)*.0032; col=look(q)*.78; print('  hidden inner lip',hid.sum())
    for j in range(3): new[-1][f'f_dc_{j}'][hid]=(col[:,j]-.5)/C0
    new[-1]['fz'][hid]=1; new[-1]['opacity'][hid]=3.
_,V,F,*_=own['face']; A0=area(V,F); A1=np.maximum(A0,area(posed[:,of['face']:of['face']+len(V)].astype(float),F).max(0)); fc=V[F].mean(1); near=np.full(len(fc),9.); 
def lid(P,k): p=c.lm[EYE[k]]; _,_,d=polyplane(P[:,:2],p[:,:2]); ins=inpoly(P[:,:2],p[:,:2]); return np.where(ins,-d,d)
for k in 'rl': near=np.minimum(near,lid(fc,k))
fb=c.dbl[own['face'][5]][F].max(1); A=np.where(((near<.0075)|((near<.014)&(fb>.0010)))&(np.abs(fc[:,2]-c.lm[159,2])<.03),A1,0); P,fi=sample(V,F,A,SP*.8); print('lids',len(P)); _q=np.minimum(lid(P,'r'),lid(P,'l')); _b=c.dbl[own['face'][5]][F[fi]].max(1)>.0010; g=splats(P,frame(V,F,fi),.78*SP*.8,.12e-3,look(P),.12+.81*np.clip((np.where(_b,.0140,.0075)-_q)/.0025,0,1),31)
PC=np.einsum('nk,nkj->nj',sample.b,posed[ex.index('blink'),of['face']:of['face']+len(V)].astype(float)[F[fi]])
for k in 'rl':
    p=c.lm[EYE[k]]; ca,cb=p[np.argmin(p[:,0])],p[np.argmax(p[:,0])]; mid=np.interp(P[:,0],[ca[0],cb[0]],[ca[1],cb[1]]); inx=(P[:,0]>ca[0]-.002)&(P[:,0]<cb[0]+.002); U=np.nonzero(inx&(P[:,1]>mid)&(np.linalg.norm(PC-P,axis=1)>.0006))[0]
    bins=np.floor((PC[U,0]-ca[0])/.0015).astype(int); mg=np.array([np.quantile(PC[U][bins==b,1],.02) if (bins==b).sum()>3 else np.nan for b in range(bins.max()+1)]); mg=np.interp(np.arange(len(mg)),np.nonzero(~np.isnan(mg))[0],mg[~np.isnan(mg)]); hc=PC[U,1]-mg[np.maximum(bins,0)]; d=lid(P[U],k); fz=U[(hc>.0011)&(d<.0028)]
    top=p[p[:,1]>np.interp(p[:,0],[ca[0],cb[0]],[ca[1],cb[1]])]; top=top[np.argsort(top[:,0])]; yt=np.interp(P[fz,0],top[:,0],top[:,1]); cs=[]
    for dy in (.0035,.0045,.0055,.0065): q=P[fz].copy(); q[:,1]=yt+dy; cs.append(look(q))
    col=np.median(cs,0); print('  folded lid',k,len(U),'frozen',len(fz),'closed travel mm',(1e3*np.quantile(np.linalg.norm(PC[U]-P[U],axis=1),[.5,.98])).round(1))
    for j in range(3): g[f'f_dc_{j}'][fz]=(col[:,j]-.5)/C0
    g['fz'][fz]=1; g['opacity'][fz]=3.
new.append(g)
eyes=[]; rad={}; 
hsv=im[...]; sc={}
for k,lb in (('r',29),('l',30)):
    p=c.lm[EYE[k]]; # radius: just behind the closed lid
    lidv=np.nonzero((c.dbl>.002)&(np.linalg.norm(c.VR-p.mean(0),axis=1)<.02))[0]; Pb=expr_verts(body,[{12:.95,13:.95}]).verts.cpu().numpy()[0].astype(float)+c.off; dd=np.linalg.norm(Pb[lidv]-c.eyeC[k],axis=1); ap=lid(c.VR[lidv],k)<.001; r=(dd[lid(Pb[lidv],k)<.002].min() if (lid(Pb[lidv],k)<.002).any() else dd.min())-.0013; dl=np.linalg.norm(p-c.eyeC[k],axis=1); print('eye',k,'closed-lid dist mm',(1e3*np.quantile(dd,[0,.05,.5])).round(1),'open lid lm',(1e3*dl.min()).round(1),'-> r',round(1e3*r,2))
    rad[k]=r; V,F=icos(c.eyeC[k],r,64); P,fi=sample(V,F,area(V,F)*((V[F].mean(1)[:,2]>c.eyeC[k][2]+.25*r)&(lid(V[F].mean(1),k)<.0060)&(lid(V[F].mean(1),k)>-9)),EP); P=c.eyeC[k]+(P-c.eyeC[k])/np.linalg.norm(P-c.eyeC[k],axis=1,keepdims=True)*r
    u=project(p).astype(np.float32); mask=np.zeros(im.shape[:2],np.uint8); cv2.fillPoly(mask,[np.rint(u).astype(np.int32)],1); mask=cv2.erode(mask,np.ones((7,7))); px=im[mask>0]; lum=px.mean(1); sat=px.max(1)-px.min(1); sc[k]=np.median(px[(lum>np.quantile(lum,.85))],0); vis=lid(P,k)<.0001
    ys,xs=np.nonzero(mask); L_=im[ys,xs].mean(1); th=np.quantile(L_,.05)+.35*(np.quantile(L_,.9)-np.quantile(L_,.05)); dk=L_<th; w_=np.bincount(ys[dk]-ys.min()); row=w_.max(); cx=np.median(xs[dk]); mmpx=1/np.linalg.norm(project(c.eyeC[k][None]+[[.001,0,r]])[0]-project(c.eyeC[k][None]+[[0,0,r]])[0]); ri=float(np.clip(row*mmpx/2,5.2,6.4)); wy=np.nonzero(w_>.85*row)[0].mean()+ys.min()
    up_=project(P); di=np.hypot(up_[:,0]-cx,up_[:,1]-wy)*mmpx; ic=np.median(im[ys[dk],xs[dk]],0); e_=np.clip((di-ri)/.5+.5,0,1)[:,None]; hidc=ic*(1-e_)+sc[k]*.85*e_; b_=np.clip(-lid(P,k)/.0005,0,1)[:,None]; col=look(P)*b_+hidc*(1-b_); print('  iris r mm',round(ri,2),'raw',round(row*mmpx/2,2),'colour',ic.round(2)); n=P-c.eyeC[k]; n/=np.linalg.norm(n,axis=1,keepdims=True); a=np.cross(n,[0,1.,0]); a/=np.linalg.norm(a,axis=1,keepdims=True); Rm=np.stack([a,np.cross(n,a),n],2); eyes.append(splats(P,Rm,.72*EP,.12e-3,col,.97,lb)); eyes[-1]['fz'][:]=1; print('  splats',len(P),'sclera',sc[k].round(2))
    c.own=[(o[0],*icos(c.eyeC[k],r),*o[3:]) if o[0]==f'eye_{k}' else o for o in c.own]
X,_,_=get(f); lab=f['seg_label']; fcl=np.isin(lab,(3,24,25,26,27,28)); dz=X[:,2]>c.mc[2]-.11
drop=fcl&dz&(ell(X)<.80); dblv=c.dbl[cKDTree(c.VR).query(X)[1]]
for k,lb in (('r',29),('l',30)):   # the delivered eyeball splats stay, none in front of the closed lid
    q=np.nonzero(lab==lb)[0]; v=X[q]-c.eyeC[k]; d=np.linalg.norm(v,axis=1); R0=rad[k]; m=(d>R0-.0008)&(v[:,2]>.3*d); X[q[m]]=c.eyeC[k]+v[m]*((R0-.0008)/d[m])[:,None]; drop[q]=True
for i,a in enumerate('xyz'): f[a]=X[:,i].astype(np.float32)

for k in 'rl': q=lid(X,k); drop|=fcl&dz&((q<.0052)|((q<.0117)&(dblv>.0010)))
_g=new[-1]
# opaque skin under the volumetric skin around the reseeded lips: nothing dark shows when the cheek stretches
nu=0
for nm in ('face','lip_lo','lip_up'):
    _,V_,F_,*_=own[nm]; fc_=V_[F_].mean(1); A_=np.maximum(area(V_,F_),area(posed[:,of[nm]:of[nm]+len(V_)].astype(float),F_).max(0)); e_=ell(fc_); A_=np.where((e_>.88)&(ell(fc_,1.9)<1)&(fc_[:,1]<c.mc[1]+.022)&(fc_[:,2]>c.mc[2]-.045)&(vnorm(V_,F_)[F_].mean(1)[:,2]>.25),A_,0)
    if A_.sum()==0: continue
    Pu,fu=sample(V_,F_,A_,.9e-3); Fu=frame(V_,F_,fu); nu_=Fu[:,:,2]*np.sign(Fu[:,2,2])[:,None]; lb_={'face':31,'lip_lo':24,'lip_up':25}[nm]; u=splats(Pu-nu_*.0016,Fu,.8e-3,.2e-3,look(Pu),.97,lb_); new.insert(0,u); nu+=len(Pu)
for nm in ('lip_lo','lip_up','face'):   # inside of the cheeks / lips
    _,V_,F_,*_=own[nm]; fc_=V_[F_].mean(1); Al=np.maximum(area(V_,F_),area(posed[:,of[nm]:of[nm]+len(V_)].astype(float),F_).max(0)); Al=np.where((ell(fc_,1.6)<1)&(np.abs(fc_[:,1]-c.ycurve(fc_[:,0]))>.0035)&(fc_[:,1]<c.mc[1]+.017)&(fc_[:,1]>c.mc[1]-.034)&(fc_[:,2]>c.mc[2]-.040)&(vnorm(V_,F_)[F_].mean(1)[:,2]>.35),Al,0)
    if Al.sum()==0: continue
    Pu,fu=sample(V_,F_,Al,1.1e-3); Fu=frame(V_,F_,fu); nu_=Fu[:,:,2]*np.sign(Fu[:,2,2])[:,None]; lb_={'face':31,'lip_lo':24,'lip_up':25}[nm]; u=splats(Pu-nu_*.0026,Fu,1.0e-3,.25e-3,np.tile([.36,.13,.12],(len(Pu),1)),.98,lb_); u['fz'][:]=1; new.insert(0,u); nu+=len(Pu)
print('underlay',nu); assert new[-1] is _g
g=new[-1]; Q=np.stack([g[a] for a in 'xyz'],1).astype(float); bad=np.zeros(len(Q),bool); tr=np.linalg.norm(PC-Q,axis=1)
for k in 'rl': q=(lid(Q,k)<-.0002)&(np.linalg.norm(Q-c.eyeC[k],axis=1)>rad[k]-.0006); bad|=q; print('lid seeds in front of the open eye',k,q.sum(),'of them moving >1mm',(q&(tr>.001)).sum())
new[-1]=take(g,~bad)
pickle.dump({'lipcol':np.median(look(np.c_[c.seam[3:8,:2]-[0,.006],c.seam[3:8,2]]),0),'own':c.own,'sclera':sc},open(O/'own.pkl','wb')); print('dropped',drop.sum(),'added',sum(len(g['x']) for g in new+eyes)); r=take(f,~drop); r['an']=np.zeros(len(r['x']),np.float32); r['fz']=np.zeros(len(r['x']),np.float32); write_ply(O/'seeded.ply',cat([r]+new+eyes))
