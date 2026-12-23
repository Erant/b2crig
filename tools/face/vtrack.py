"""vtrack.py DET.npz OUT.npz [focal px]: landmarks -> MHR expression [T,72], gaze [T,2], head pose; identity offset shared over the clip"""
from facerig import *
from scipy.ndimage import gaussian_filter1d
import time
t0=time.time(); d=np.load(sys.argv[1]); L=d['lm'].astype(float); ok=d['ok']; w,h=d['wh']; fo=float(sys.argv[3]) if len(sys.argv)>3 else 1.2*max(w,h); nm=[str(x) for x in d['names']]; bs={n:d['bs'][:,i] for i,n in enumerate(nm)}
body=MHRBody(S/'mhr.npz'); import pickle; rg=Rig.__new__(Rig); rg.__dict__.update(pickle.load(open(E/'a/rig.pkl','rb'))); V=body.verts_canon.astype(float); M=np.load(E/'reg/lm.npz')['mesh'][:468]
UPL=[61,185,40,39,37,0,267,269,270,409,291,78,191,80,81,82,13,312,311,310,415,308]; LOL=[146,91,181,84,17,314,405,321,375,95,88,178,87,14,317,402,318,324]
# landmark -> mesh vertices (lips only to their own lip)
up=rg.upper; near=np.linalg.norm(V-M[13],axis=1)<.05; cand={'u':np.nonzero(near&up)[0],'l':np.nonzero(near&~up)[0],'a':np.nonzero(np.linalg.norm(V-M[1],axis=1)<.16)[0]}; idx=np.zeros((468,4),int); ww=np.zeros((468,4))
for i in range(468): c_=cand['u' if i in UPL else 'l' if i in LOL else 'a']; dd,j=cKDTree(V[c_]).query(M[i],k=4); idx[i]=c_[j]; k=1/(dd+1e-4); ww[i]=k/k.sum()
D=np.zeros((72,468,3)); 
for a in range(0,72,12): P=expr_verts(body,[{k:.5} for k in range(a,a+12)]).verts.cpu().numpy(); D[a:a+12]=((P-V)[:,idx]*ww[None,:,:,None]).sum(2)/.5
hc=body.joints_canon[rg.jh].astype(float); X0=M-hc; use=np.ones(468); use[[i for i in range(468) if M[i,2]<M[1,2]-.085]]=.25   # head outline landmarks slide: low weight
lip=np.isin(np.arange(468),UPL+LOL); use[lip]=6.; IL=np.isin(np.arange(468),[13,14,82,87,312,317,81,178,311,402,80,88,310,318,78,308]); use[IL]=14.; fr=np.nonzero(ok)[0]; T=len(fr); G=torch.float64; dv='cuda'; t_=lambda x:torch.as_tensor(np.asarray(x),dtype=G,device=dv)
Y=t_(L[fr,:468]); siz=t_(np.linalg.norm(L[fr][:,10]-L[fr][:,152],axis=1)).clamp(min=20); Dt=t_(D).permute(1,2,0); X=t_(X0); dl=torch.zeros(468,3,dtype=G,device=dv); W_=t_(use); cx,cy=w/2,h/2
def exp(w):
    th=w.norm(dim=-1).clamp(min=1e-9)[...,None,None]; K=torch.zeros(*w.shape[:-1],3,3,dtype=G,device=dv); a,b,c=w.unbind(-1); K[...,0,1]=-c;K[...,0,2]=b;K[...,1,0]=c;K[...,1,2]=-a;K[...,2,0]=-b;K[...,2,1]=a; K=K/th; return torch.eye(3,dtype=G,device=dv)+torch.sin(th)*K+(1-torch.cos(th))*K@K
GLR=torch.diag(t_([1.,-1,-1])); R=GLR.repeat(T,1,1); z=fo*.17/siz.cpu().numpy()*1.0; ce=L[fr,:468].mean(1); t=t_(np.stack([(ce[:,0]-cx)*z/fo,(ce[:,1]-cy)*z/fo,z],1))-(GLR@X.mean(0)); e=torch.zeros(T,72,dtype=G,device=dv)
prior=torch.full((72,),.25,dtype=G,device=dv); 
for k in (24,32,33,70,71,56,57,0,1,12,13): prior[k]=.6
nrm=t_(vnorm(V,body.faces.astype(int))[idx[:,0]])
def step(R,t,e,dl,ex=True,lam=1e-6):
    Q=X+dl+torch.einsum('ijk,tk->tij',Dt,e); C_=torch.einsum('tij,tnj->tni',R,Q); P=C_+t[:,None]; iz=1/P[...,2]; r=torch.stack([fo*P[...,0]*iz+cx,fo*P[...,1]*iz+cy],-1)-Y
    J=torch.zeros(T,468,2,3,dtype=G,device=dv); J[...,0,0]=fo*iz;J[...,1,1]=fo*iz;J[...,0,2]=-fo*P[...,0]*iz**2;J[...,1,2]=-fo*P[...,1]*iz**2
    sk=torch.zeros(T,468,3,3,dtype=G,device=dv); a,b,c=C_.unbind(-1); sk[...,0,1]=c;sk[...,0,2]=-b;sk[...,1,0]=-c;sk[...,1,2]=a;sk[...,2,0]=b;sk[...,2,1]=-a
    Jx=J@R[:,None]; F=torch.cat([J@sk,J]+([torch.einsum('tnab,nbk->tnak',Jx,Dt)] if ex else []),-1)
    n=torch.einsum('tij,nj->tni',R,nrm); vis=(-(n*P/P.norm(dim=-1,keepdim=True)).sum(-1)).clamp(0,.4)/.4*.97+.03; s=(.008*siz)[:,None]; q=r.norm(dim=-1)/s; wt=W_*vis/(1+q**2/6)/s**2; return r,F,wt,Jx
for it in range(60):
    ex=it>=12; r,F,wt,Jx=step(R,t,e,dl,ex); A=torch.einsum('tnai,tn,tnaj->tij',F,wt,F); g=torch.einsum('tnai,tn,tna->ti',F,wt,r); m=F.shape[-1]; A=A+torch.eye(m,dtype=G,device=dv)*1e-4*A.diagonal(dim1=1,dim2=2).mean(-1)[:,None,None]*(1e-3 if it>5 else 1)
    if ex: pr=3./prior**2; A[:,range(6,m),range(6,m)]+=pr; g[:,6:]+=pr*e
    dx=-torch.linalg.solve(A,g); R=exp(dx[:,:3])@R; t=t+dx[:,3:6]
    if ex: e=(e+dx[:,6:]).clamp(-.5,1.6)
    if it>=15 and it%3==0:   # identity: one 3D offset per landmark for the whole clip
        r,_,wt,Jx=step(R,t,e,dl); H=torch.einsum('tnai,tn,tnaj->nij',Jx,wt,Jx)+torch.eye(3,dtype=G,device=dv)*(T*.12/.006**2)*t_(1+5.*lip)[:,None,None]; b=torch.einsum('tnai,tn,tna->ni',Jx,wt,r)+(T*.12/.006**2)*t_(1+5.*lip)[:,None]*dl; dl=dl-torch.linalg.solve(H,b)
        for a_,b_ in ((13,14),(82,87),(312,317),(81,178),(311,402),(80,88),(310,318)): m_=(dl[a_]+dl[b_])/2; dl[a_]=m_; dl[b_]=m_   # closed lips stay closed in the neutral
r,_,wt,_=step(R,t,e,dl); px=(r.norm(dim=-1)/siz[:,None]).median(1).values.cpu().numpy(); e=e.cpu().numpy(); Rn=R.cpu().numpy(); tn=t.cpu().numpy(); yaw=np.degrees(np.arctan2(Rn[:,0,2],-Rn[:,2,2])*1.0)
# blink from the blendshape score, as a closure fraction of this person's own range
def frac(k): s=bs[k][fr]; lo=np.quantile(s,.3); hi=max(.55,np.quantile(s,.995)); return np.clip((s-lo-.08)/(hi-lo-.12),0,1)
bk=np.stack([frac('eyeBlinkRight'),frac('eyeBlinkLeft')],1); gz=[]
for ir,(k,s_) in ((468,('r',0)),(473,('l',0))): # iris centre back on the eyeball -> direction
    c0=body.joints_canon[[str(n) for n in body.mhr.character_torch.skeleton.joint_names].index(f'{k}_eye')]-hc; p=L[fr,ir]; Ce=np.einsum('tij,j->ti',Rn,c0)+tn; ray=np.c_[(p[:,0]-cx)/fo,(p[:,1]-cy)/fo,np.ones(T)]; q=ray*(Ce[:,2:]-.011)-Ce; q=np.einsum('tji,tj->ti',Rn,q); gz.append(np.degrees(np.arcsin(np.clip(q[:,:2]/.0118,-.7,.7))))
gz=np.array(gz); far=np.array([yaw,-yaw]).T; wv=np.clip(np.stack([1+yaw/40,1-yaw/40]),.1,2); g_=(gz*wv[...,None]).sum(0)/wv.sum(0)[:,None]; g_-=np.median(g_,0); g_[bk.max(1)>.4]=np.nan
for j in range(2): v=~np.isnan(g_[:,j]); g_[:,j]=np.interp(np.arange(T),np.nonzero(v)[0],g_[v,j]) if v.any() else 0
e[:,12:14]=0; full=lambda x:np.stack([np.interp(np.arange(len(L)),fr,x[:,j]) for j in range(x.shape[1])],1); fps=float(d['fps']); e=gaussian_filter1d(full(e),.03*fps,axis=0); 
np.savez(sys.argv[2],expr=e,blink=full(bk),gaze=gaussian_filter1d(full(g_),.03*fps,axis=0),yaw=full(yaw[:,None])[:,0],R=Rn,t=tn,fps=fps,err=px,fr=fr,wh=d['wh'],fo=fo); print(f'tracked {T} frames in {time.time()-t0:.1f} s | median landmark error {100*np.median(px):.2f} % of face height | identity offset {1e3*float(dl.norm(dim=1).median()):.1f} mm | yaw {yaw.min():.0f}..{yaw.max():.0f}')
