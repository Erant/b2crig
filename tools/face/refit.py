"""refit.py TAG [iters]: drop the deep splats behind the lips / lids, refit opacity + colour of what is left to the
delivered splat's own renders (geometry frozen, no growth). E/<tag>/surgery.ply -> refit.ply"""
from facerig import *
import pickle,shutil,time,os
tag=sys.argv[1]; it=int(sys.argv[2]) if len(sys.argv)>2 else 2000; TH=float(os.environ.get('DEEP','7')) 
O=E/tag; body=MHRBody(S/'mhr.npz'); r=Rig(body); r.__dict__.update(pickle.load(open(O/'rig.pkl','rb'))); f=load_fields(O/os.environ.get('SRC','surgery.ply')); X,_,_=get(f)
def depth(r,X):
    nr=vnorm(r.VR,r.F); fr=np.nonzero((np.linalg.norm(r.VR-r.lm[1],axis=1)<.12)&(nr[:,2]>.1)&~r.eyev)[0]; d,i=cKDTree(r.VR[fr][:,:2]).query(X[:,:2],k=6); w=1/(d+1e-3)**2; return ((r.VR[fr][i][:,:,2]*w).sum(1)/w.sum(1))-X[:,2]
dep=depth(r,X); lab=f['seg_label']; mo=((X[:,0]-r.mc[0])/.036)**2+((X[:,1]-r.mc[1]+.001)/.022)**2<1; ez=np.zeros(len(X),bool)
for k in 'rl': p=r.lm[EYE[k]]; ez|=inpoly(X[:,:2],p[:,:2])|(polyplane(X[:,:2],p[:,:2])[2]<.0072)
drop=(mo|ez)&(dep*1e3>TH)&~np.isin(lab,(26,27,28,29,30,31,4,23))&(X[:,2]>r.mc[2]-.11); print('dropped',drop.sum()); f=take(f,~drop); write_ply(O/'dropped.ply',f)
X=X[~drop]; dp=dep[~drop]*1e3; k_=(f['an']==0)&np.isin(f['seg_label'],(0,3,24,25,26))&(dp>3.5)&(X[:,2]>r.mc[2]-.075)&(X[:,1]<r.mc[1]+.0165)&(X[:,1]>r.mc[1]-.033)&(((X[:,0]-r.mc[0])/(.036*1.6))**2+((X[:,1]-r.mc[1]+.001)/(.022*1.6))**2<1); print('behind the opaque skin, dropped',k_.sum()); f=take(f,~k_); X=X[~k_]; dp=dp[~k_]
lab=f['seg_label']; sk=np.isin(lab,(3,24,25))&(f['an']==0)&(X[:,2]>r.mc[2]-.12)
re=np.zeros(len(X),bool)
for k in 'rl': re|=np.linalg.norm(X[:,:2]-r.lm[EYE[k]].mean(0)[:2],axis=1)<.034
re&=sk&(dp>5)&(X[:,1]>r.mc[1]+.03); jw=sk&(dp>6)&(np.abs(X[:,0]-r.mc[0])<.032)&(X[:,1]<r.ycurve(X[:,0])-.002)&(X[:,1]>r.mc[1]-.045); re|=sk&(dp>6)&(np.abs(X[:,0]-r.mc[0])<.045)&(X[:,1]>=r.ycurve(X[:,0])-.002)&(X[:,1]<r.mc[1]+.034); f['seg_label'][re]=0; f['seg_label'][jw]=26; f['seg_conf'][re|jw]=1; f['bg']=None if False else f['seg_label'].copy(); f.pop('bg'); print('deep splats made rigid: head',re.sum(),'jaw',jw.sum())
_,C_,o_=get(f); C_=C_.copy(); deep=(f['an']==0)&~np.isin(f['seg_label'],(29,30,31))&(dp>3)&(X[:,2]>r.mc[2]-.13)
yc=r.ycurve(np.clip(X[:,0],r.x0,r.x1)); lo=f['seg_label']==26
# the opening = a box: corners in x, from the seam down (jaw-borne splats: from the seam up)
sx,sy=np.sqrt(C_[:,0,0]),np.sqrt(C_[:,1,1]); gx=np.maximum(r.x0+.001-X[:,0],X[:,0]-r.x1+.001); gy=np.where(lo,yc-.002-X[:,1],np.where(X[:,1]>r.mc[1]-.03,X[:,1]-yc-.001,r.mc[1]-.04-X[:,1])); reach=deep&(gx<3*sx)&(gy<3*sy)
usex=gx/sx>gy/sy; gap=np.where(usex,gx,gy); hz=reach&(gap<.0015); sq=reach&~hz
for ax,m_ in ((0,sq&usex),(1,sq&~usex)):
    k=np.nonzero(m_)[0]; s2=C_[k,ax,ax]; w=np.minimum(1,(gap[k]/3)**2/s2); c_=C_[k][:,:,ax]; C_[k]-=((1-w)/s2)[:,None,None]*np.einsum('ni,nj->nij',c_,c_)
f0=f; f=put(f,X,C_,o_); 
for q in f:
    if q.startswith(('scale','rot','opac')): f[q]=np.where(sq,f[q],f0[q])
print('across the opening: dropped',hz.sum(),'squeezed',sq.sum()); f=take(f,~hz); X=X[~hz]; dp=dp[~hz]; write_ply(O/'dropped.ply',f)
ds=O/'ds'; shutil.rmtree(ds,ignore_errors=True); (ds/'images').mkdir(parents=True); T=face_target(body)+np.array([0,.02,0]); vs=[(a,e) for e in (-30,-15,0,15,30) for a in np.linspace(-60,60,13)+(e%2)*3]
Wd,H,fx=720,880,2100.; K=C.Intrinsics(Wd,H,fx,fx,Wd/2,H/2); poses=[C.circular_orbit(T,.7,e,1,a,0.)[0] for a,e in vs]; nm=[f'h{i:03d}' for i in range(len(vs))]; C.write_cameras(ds/'cams.json',K,poses,nm)
subprocess.run([str(B.B2CTRAIN),'render','--splat',str(W/'run/ply/scene.ply'),'--cameras',str(ds/'cams.json'),'--output-dir',str(ds/'r'),'--background','0,0,0'],check=True,capture_output=True)
GL=np.diag([1.,-1,-1]); L=[]
for i,((R,p),n) in enumerate(zip(poses,nm)):
    im=cv2.imread(str(ds/'r'/f'{n}.png'),-1).astype(np.float32); 
    if im.shape[2]==4: al=im[:,:,3:]/255; im=np.dstack([np.where(al>0,np.minimum(im[:,:,:3]/np.maximum(al,1e-6),255),0) if STRAIGHT else im[:,:,:3],im[:,:,3:]]) if (STRAIGHT:=True) else im
    cv2.imwrite(str(ds/'images'/f'{n}.png'),np.clip(im+.5,0,255).astype(np.uint8)); Rw=(np.asarray(R)@GL).T; t=-Rw@p; q=Ro.from_matrix(Rw).as_quat(); L.append(f"{i+1} {q[3]} {q[0]} {q[1]} {q[2]} {t[0]} {t[1]} {t[2]} 1 {n}.png\n\n")
(ds/'cameras.txt').write_text(f'1 PINHOLE {Wd} {H} {fx} {fx} {Wd/2} {H/2}\n'); (ds/'images.txt').write_text(''.join(L)); (ds/'points3D.txt').write_text(''); shutil.copy(O/'dropped.ply',ds/'init.ply')
t0=time.time(); lr=['--lr-mean','1e-12','--lr-mean-end','1e-12','--mean-noise-weight','0','--lr-scale','1e-12','--lr-rotation','1e-12','--opac-decay','0','--refine-every','1000000','--growth-stop-iter','0','--split-at-screen-size','0','--lr-opac','0.015','--lr-coeffs-dc','0.003','--lr-coeffs-sh-scale','20']
fz=f['fz']>0; RN=6; keys=[k for k in f if k=='opacity' or k.startswith('f_')]; g=f
an=f['an']>0
for rd in range(RN):
    lr[lr.index('--lr-opac')+1]='0.012' if rd<RN-2 else '1e-9'
    subprocess.run([str(B.B2CTRAIN),str(ds),'--total-train-iters',str(it//RN),'--export-path',str(O),'--export-name','trained.ply','--export-every',str(it//RN),'--sh-degree','3','--seed',str(rd),'--background-color','.5,.5,.5','--background-noise-strength','.5',*lr],check=True,stdout=open(O/'train.log','w'),stderr=subprocess.STDOUT)
    g=load_fields(O/'trained.ply'); assert len(g['x'])==len(f['x']) and np.isfinite(g['x']).all(); h={k:v.copy() for k,v in f.items()}
    for k in keys: h[k]=np.where(fz,f[k],g[k])
    h['opacity']=np.where(an,f['opacity'],h['opacity']); write_ply(ds/'init.ply',h); g=h
print('refit s',round(time.time()-t0,1))
near=np.linalg.norm(X-r.lm[1],axis=1)<.13
for k in f:
    if k=='opacity' or k.startswith('f_'): f[k]=np.where(near,g[k],f[k])
lipc=pickle.load(open(O/'own.pkl','rb'))['lipcol']; h=np.abs(X[:,1]-r.ycurve(X[:,0])); li=np.isin(f['seg_label'],(24,25)); inx=(X[:,0]>r.x0-.001)&(X[:,0]<r.x1+.001); e=np.nonzero(li&(h<.0020)&inx)[0]; dc=lambda i:.5+C0*np.stack([f[f'f_dc_{j}'][i] for j in range(3)],1)
col=dc(e); lb=f['seg_label'][e]; ref=np.zeros_like(col)
for q in (24,25): s_=np.nonzero(li&(f['seg_label']==q)&(h>.0024)&(h<.0045)&inx)[0]; ref[lb==q]=np.median(dc(s_)[cKDTree(X[s_,:1]).query(X[e[lb==q],:1],k=25)[1]],1)
w=np.clip(h[e]/.0020,0,1)[:,None]; fl_=np.where((lb==24)[:,None],.60+.32*w,.28+.6*w); col=np.clip(col,ref*fl_,ref*(.80+.25*w))
_i=cKDTree(np.c_[X[e],lb*1.]).query(np.c_[X[e],lb*1.],k=14)[1]; col=np.where((h[e]<.0016)[:,None],np.median(col[_i],1),col)
for q in range(45): f[f'f_rest_{q}'][e]*=(h[e]>.0014)
for j in range(3): f[f'f_dc_{j}'][e]=(col[:,j]-.5)/C0
# seeds that no view saw keep arbitrary colours: pull outliers to their neighbours' median, view-dependence off
for q,lim in ((24,.13),(25,.13),(31,.20)):
    k=np.nonzero((f['an']>0)&(f['fz']==0)&(f['seg_label']==q))[0]
    if len(k)<50: continue
    full=dc(k); sh=np.stack([f[f'f_rest_{j}'][k] for j in range(45)],1); med=np.median(full[cKDTree(X[k]).query(X[k],k=40)[1]],1); sm=np.linalg.norm(sh,axis=1); bad=(np.abs(full-med).max(1)>lim)|(sm>4*np.median(sm)); 
    for j in range(3): f[f'f_dc_{j}'][k[bad]]=(med[bad,j]-.5)/C0
    for j in range(45): f[f'f_rest_{j}'][k[bad]]=0
    print('colour outliers',q,bad.sum(),'of',len(k))
f.pop('fz'); f.pop('an'); write_ply(O/'final.ply',f)
