"""Face rig without diffusion: registered face cage split at the lips, eyeballs, generic ICT mouth.
build() -> E/<tag>/{scene.ply,rig.npz}; layers()/pose() give the cage. Classes 24/25 lower/upper lip region, 26/27/28
lower teeth+tongue / upper teeth / socket, 29/30 eyeballs, 31 lids."""
from common import *
from plyfile import PlyData
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as Ro
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from b2crig.rig import lbs, joint_split as JS
from b2crig.export.gltf import write_ply
C0=.28209479
EYE={'r':[33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7],'l':[263,466,388,387,386,385,384,398,362,382,381,380,374,373,390,249]}
INNER_UP=[78,191,80,81,82,13,312,311,310,415,308]; INNER_LO=[78,95,88,178,87,14,317,402,318,324,308]
def rigid(a,b):
    a0,b0=a.mean(0),b.mean(0); U,s,W=np.linalg.svd((b-b0).T@(a-a0)); R=U@np.diag([1,1,np.sign(np.linalg.det(U@W))])@W; return R,b0-R@a0
def vnorm(V,F):
    n=np.zeros_like(V); f=np.cross(V[F[:,1]]-V[F[:,0]],V[F[:,2]]-V[F[:,0]])
    for k in range(3): np.add.at(n,F[:,k],f)
    return n/np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
def sub(V,F,keep):
    F=F[keep]; u=np.unique(F); m=-np.ones(len(V),int); m[u]=np.arange(len(u)); return u,m[F]
def expr_verts(body,ex):
    e=body.expr.repeat(len(ex),1).clone()
    for i,d in enumerate(ex):
        for k,a in d.items(): e[i,k]+=a
    return body.pose(body.body0.expand(len(ex),-1),expr=e)
def sample(V,F,A,sp):
    """systematic area sampling (faces in spatial order) + an R2 sequence inside each face: few holes, few clumps"""
    fc=V[F].mean(1); q=np.floor((fc-fc.min(0))/.004).astype(int); od=np.lexsort((np.where(q[:,1]%2,-q[:,0],q[:,0]),q[:,1])); cum=np.r_[0,np.cumsum(A[od])]/sp**2; n=np.diff(np.floor(cum+.37)).astype(int); fi=np.repeat(od,n); k=np.arange(len(fi)); r1=(.5+k*.7548776662)%1; r2=(.5+k*.5698402910)%1; s=np.sqrt(r1); b=np.stack([1-s,s*(1-r2),s*r2],1); sample.b=b; return np.einsum('nk,nkj->nj',b,V[F[fi]]),fi
def inpoly(P,Q):
    x,y=P[:,0],P[:,1]; r=np.zeros(len(P),bool); j=len(Q)-1
    for i in range(len(Q)):
        a,b=Q[i],Q[j]; c=(a[1]>y)!=(b[1]>y); r^=c&(x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1]+1e-12)+a[0]); j=i
    return r
def hull_images():
    d=E/'reg/hull'; d.mkdir(exist_ok=True); HA=[-75,-60,-50,-40,-30,-20,20,30,40,50,60,75]; c0=np.load(E/'reg/lm3d1.npy'); HK=C.Intrinsics(1000,1200,2400.,2400.,500.,600.); HP=[C.circular_orbit(c0,.7,0,1,a,0.)[0] for a in HA]
    if not (d/'v0.png').exists():
        C.write_cameras(d/'cams.json',HK,HP,[f'v{i}' for i in range(len(HA))]); subprocess.run([str(B.B2CTRAIN),'render','--splat',str(W/'run/ply/scene.ply'),'--cameras',str(d/'cams.json'),'--output-dir',str(d),'--background','0,0,0'],check=True,capture_output=True)
    HI=[cv2.imread(str(d/f'v{i}.png'),-1) for i in range(len(HA))]; assert HI[0].shape[2]==4; return HK,HP,[h[:,:,3]/255. for h in HI]
def outside(P,H):
    HK,HP,HI=H; b=np.zeros(len(P),bool)
    for (Rh_,ph_),al in zip(HP,HI): q=(P-ph_)@np.asarray(Rh_); u=np.rint(HK.cx+HK.fx*q[:,0]/-q[:,2]).astype(int).clip(0,999); v=np.rint(HK.cy-HK.fy*q[:,1]/-q[:,2]).astype(int).clip(0,1199); b|=al[v,u]<.5
    return b
class Rig:
    def __init__(s,body):
        s.body=body; V=body.verts_canon.astype(float); F=body.faces.astype(int); s.V=V;s.F=F
        lm=np.load(E/'reg/lm.npz'); s.lm=lm['splat'][:478]; use=np.arange(468); use=use[(lm['splat_err'][use]<8)&(lm['mesh_err'][use]<8)]
        # the body fit may hold the head off the splat by centimetres: rigid first (inliers), then a local warp
        A_,B_=lm['mesh'][use],lm['splat'][use]; ok=np.ones(len(use),bool)
        for _ in range(6): R_,t_=rigid(A_[ok],B_[ok]); e=np.linalg.norm(A_@R_.T+t_-B_,axis=1); ok=e<max(.006,2.5*np.median(e))
        RG=lambda X:X@R_.T+t_; shift=np.median(np.linalg.norm(RG(A_)-A_,axis=1)); print('rigid head shift mm %.1f rot deg %.1f residual mm %.1f'%(1e3*shift,np.degrees(np.arccos(np.clip((np.trace(R_)-1)/2,-1,1))),1e3*np.median(e)))
        disp=B_-RG(A_); ok=np.linalg.norm(disp-np.median(disp,0),axis=1)<.012; use,disp=use[ok],disp[ok]; fall=.03+1.5*shift
        near=cKDTree(lm['mesh'][use]).query(V)[0]; h=np.nonzero(near<.012+fall)[0]
        f=RBFInterpolator(lm['mesh'][use],disp,kernel='thin_plate_spline',smoothing=3e-5,degree=1,neighbors=80)(V[h]); w=np.clip(1-(near[h]-.008)/fall,0,1); w=w*w*(3-2*w); wl=np.clip(1-(near[h]-.008)/.03,0,1); wl=wl*wl*(3-2*wl)
        s.off=np.zeros_like(V); s.off[h]=(RG(V[h])-V[h])*w[:,None]+np.clip(f,-.012,.012)*wl[:,None]; s.VR=V+s.off
        # jaw motion from e24 tells upper from lower lip
        P=expr_verts(body,[{24:.5},{12:.95,13:.95}]).verts.cpu().numpy(); s.dj=np.linalg.norm(P[0]-V,axis=1); s.dbl=np.linalg.norm(P[1]-V,axis=1)
        s.seamU,s.seamL=2744,2743
        # seam curve from the splat's inner-lip landmarks: x -> y, z
        a=np.array([s.lm[i] for i in INNER_UP]); b=np.array([s.lm[i] for i in INNER_LO]); c=(a+b)/2; o=np.argsort(c[:,0]); s.seam=c[o]
        # chin: rigid jaw
        J=np.nonzero((s.dj>.8*s.dj.max())&(V[:,1]<V[s.seamL,1]-.018))[0]; s.chin=J
        s.jh=[str(n) for n in body.mhr.character_torch.skeleton.joint_names].index('c_head'); names=[str(n) for n in body.mhr.character_torch.skeleton.joint_names]
        s.eyeC={k:body.joints_canon[names.index(f'{k}_eye')].astype(float) for k in 'rl'}
        for k in 'rl':
            s.eyeC[k]=s.eyeC[k]+s.off[cKDTree(s.VR).query(s.lm[EYE[k]])[1]].mean(0)
    # ---- mouth from ICT
    def hull(s):
        """pull the registered face inside the splat's own silhouette, as one smooth displacement"""
        np.save(E/'reg/lm3d1.npy',s.lm[1]); H=hull_images(); V=s.VR.copy(); nr=vnorm(V,s.F); k=np.nonzero((np.linalg.norm(V-s.lm[1],axis=1)<.095)&(nr[:,2]>-.2)&~s.eyev&(V[:,1]<s.lm[1][1]+.075)&(V[:,1]>s.lm[152][1]+.004))[0]; tr=cKDTree(V[k]); dd,ii=tr.query(V,k=24); print('outside the hull before',outside(V[k],H).sum(),'of',len(k))
        for it in range(8):
            P=V[k].copy(); t=np.zeros(len(k))
            for _ in range(12):
                b=outside(P,H)
                if not b.any(): break
                P[b]-=nr[k][b]*.0005; t[b]+=.0005
            if t.max()==0: break
            w=np.exp(-.5*(dd/.005)**2); far=np.clip(1-dd[:,0]/.010,0,1); V-=((w[:,:,None]*(nr[k]*t[:,None])[ii]).sum(1)/np.maximum(w.sum(1),1e-9)[:,None])*far[:,None]*(~s.eyev)[:,None]
        print('after',outside(V[k],H).sum(),'max shift mm',(1e3*np.linalg.norm(V-s.VR,axis=1).max()).round(1)); D=V-s.VR; D*=np.minimum(1,.0035/np.maximum(np.linalg.norm(D,axis=1),1e-9))[:,None]
        T0=cKDTree(s.VR[k]); mv=lambda P:(lambda d,i:P+(D[k][i]*np.exp(-.5*(d/.003)**2)[:,:,None]).sum(1)/np.maximum(np.exp(-.5*(d/.003)**2).sum(1),1e-9)[:,None])(*T0.query(P,k=12))
        lm=np.asarray(s.lm); ok=np.isfinite(lm).all(1)&(np.linalg.norm(lm-lm[1],axis=1)<.12); s.lm=lm.copy(); q=mv(lm[ok]); s.lm[ok]=q; s.seam=s.seam.copy(); s.seam[:]=mv(s.seam); s.off+=D; s.VR=s.VR+D; print('hull shift mm: median',(1e3*np.median(np.linalg.norm(D[k],axis=1))).round(2),'seam',(1e3*np.abs(D[k]).max(0)).round(1),'left outside',outside(s.VR[k],H).sum()); return s
    def ict(s):
        # ICT-FaceKit (MIT) neutral + jawOpen: assets/ict_mouth.npz
        z=np.load(ASSETS/'ict_mouth.npz'); N,F,Jw=z['neutral'].astype(float),z['faces'],z['jaw_open'].astype(float)
        mp68=[1225,1888,1052,367,1719,1722,2199,1447,966,3661,4390,3927,3924,2608,3272,4088,3443,268,493,1914,2044,1401,3615,4240,4114,2734,2509,978,4527,4942,4857,1140,2075,1147,4269,3360,1507,1542,1537,1528,1518,1511,3742,3751,3756,3721,3725,3732,5708,5695,2081,0,4275,6200,6213,6346,6461,5518,5957,5841,5702,5711,5533,6216,6207,6470,5517,5966]
        pair={36:33,37:160,38:158,39:133,40:153,41:144,42:362,43:385,44:387,45:263,46:373,47:380,27:168,30:1,33:2,48:61,51:0,54:291,57:17,60:78,62:13,64:308,66:14,8:152}
        a=N[[mp68[k] for k in pair]]; b=np.array([s.lm[v] for v in pair.values()]); w=np.array([6. if k>=48 else 1. for k in pair])
        for _ in range(10):
            a0,b0=(w[:,None]*a).sum(0)/w.sum(),(w[:,None]*b).sum(0)/w.sum(); U,S_,W_=np.linalg.svd((w[:,None]*(b-b0)).T@(a-a0)); D_=np.diag([1,1,np.sign(np.linalg.det(U@W_))]); R=U@D_@W_; sc=(S_*np.diag(D_)).sum()/(w[:,None]*(a-a0)**2).sum(); tr=b0-sc*R@a0
        e=1e3*np.linalg.norm(sc*a@R.T+tr-b,axis=1); print('ICT scale %.5f landmark residual mm'%sc,dict(zip(pair,e.round(1).tolist())))
        X=sc*N@R.T+tr; nr=vnorm(s.VR,s.F); fr=np.nonzero((np.linalg.norm(s.VR-s.lm[13],axis=1)<.07)&(nr[:,2]>.1))[0]
        Tt=X[17039:21451]; di,i=cKDTree(s.VR[fr][:,:2]).query(Tt[:,:2],k=5); w=1/(di+5e-4)**2; cl=(s.VR[fr][i][:,:,2]*w).sum(1)/w.sum(1)-Tt[:,2]; push=max(0,.0050-np.quantile(cl,.01)); print('teeth clearance mm p1/p10 %.1f %.1f -> push back %.1f'%(1e3*np.quantile(cl,.01),1e3*np.quantile(cl,.1),1e3*push)); X[11248:21451,2]-=push; s.ictX=X; dJ=sc*(Jw-N)@R.T
        X[17039:19247,1]-=.0015
        inr=lambda a,b:(F>=a).all(1)&(F<b).all(1); parts={}
        w=np.linalg.norm(dJ,axis=1); s.jw=np.clip(w/np.median(w[19247:21451]),0,1); fj=s.jw[F].mean(1); g=inr(14062,17039)
        parts=dict(teeth_up=inr(17039,19247),teeth_lo=inr(19247,21451),gum_up=g&(fj<.5),gum_lo=g&(fj>=.5),socket=inr(11248,13294))
        s.parts={k:(lambda u,f:(X[u],f,u))(*sub(X,F,m)) for k,m in parts.items() if m.any()}
        return s
    # ---- mesh side of the lips / eyes
    def topology(s):
        V,F=s.VR,s.F; s.mc=s.seam[len(s.seam)//2]; d=np.linalg.norm(V-s.mc,axis=1); x0,x1=s.seam[0,0],s.seam[-1,0]; s.x0,s.x1=x0,x1
        yc=s.ycurve(V[:,0]); upper=V[:,1]>yc; inl=(V[:,0]>x0-.001)&(V[:,0]<x1+.001)&(np.abs(V[:,1]-yc)<.006)&(d<.04); idx=np.nonzero(inl)[0]; t=cKDTree(V[idx,:2])
        for i,nb in zip(idx,t.query_ball_point(V[idx,:2],.006)): upper[i]=s.dj[i]<.5*s.dj[idx[nb]].max()
        s.upper=upper; m=upper[F]; mixed=m.any(1)&~m.all(1); cx=V[F].mean(1); s.web=mixed&(cx[:,0]>x0)&(cx[:,0]<x1)&(np.linalg.norm(cx-s.mc,axis=1)<.04)
        s.region=(np.linalg.norm(V-s.mc,axis=1)<.045)&(vnorm(V,F)[:,2]>-.5)
        ev=np.zeros(len(V),bool)
        for k in 'rl':
            p=s.lm[EYE[k]]; ev|=inpoly(V[:,:2],p[:,:2])&(np.abs(V[:,2]-p[:,2].mean())<.03)&(s.dbl<.0015)
        s.eyev=ev; s.eyef=ev[F].any(1)
        # snap the lids' margin (the ring between eyeball and lid faces) onto the splat's eye contour
        rim=np.setdiff1d(np.unique(F[s.eyef]),np.nonzero(ev)[0]); dl=np.zeros((len(rim),3))
        for k in 'rl':
            p=s.lm[EYE[k]]; m_=np.linalg.norm(V[rim]-p.mean(0),axis=1)<.025; q,_,dd=polyplane(V[rim][m_][:,:2],p[:,:2]); print('lid rim off contour mm',k,(1e3*np.quantile(dd,[.5,.95])).round(1)); dl[m_,:2]=q-V[rim][m_][:,:2]
        dd,ii=cKDTree(V[rim]).query(V,k=6); w=np.exp(-(dd/.003)**2); w_=w.sum(1); mv=(w[:,:,None]*dl[ii]).sum(1)/np.maximum(w_,1e-9)[:,None]*np.clip(np.exp(-(dd[:,0]/.004)**2),0,1)[:,None]; mv[ev]=0; s.off+=mv; s.VR=V=s.V+s.off
        s.hull(); print('web faces',s.web.sum(),'eye faces',s.eyef.sum(),'region verts',s.region.sum()); return s
    def ycurve(s,x): 
        c=s.seam; y=np.interp(x,c[:,0],c[:,1]); return y
    # ---- splats
def get(f): 
    X=np.stack([f[k] for k in 'xyz'],1).astype(float); C=JS._cov(np.stack([f[f'scale_{i}'] for i in range(3)],1).astype(float),np.stack([f[f'rot_{i}'] for i in range(4)],1).astype(float)); return X,C,1/(1+np.exp(-f['opacity'].astype(float)))
def put(f,X,C,o):
    sl,q=JS._decompose(C); g={k:v.copy() for k,v in f.items()}
    for i,k in enumerate('xyz'): g[k]=X[:,i].astype(np.float32)
    for i in range(3): g[f'scale_{i}']=sl[:,i].astype(np.float32)
    for i in range(4): g[f'rot_{i}']=q[:,i].astype(np.float32)
    o=np.clip(o,1e-4,.99); g['opacity']=np.log(o/(1-o)).astype(np.float32); return g
def half(X,C,o,P,N,sign):
    """moments of each Gaussian truncated to the sign side of its own plane"""
    from scipy.special import ndtr
    t=((X-P)*N).sum(1); Sn=np.einsum('nij,nj->ni',C,N); s2=(Sn*N).sum(1); s_=np.sqrt(s2); a=-sign*t/s_; m=1-ndtr(a); lam=JS.PHI(a)/np.maximum(m,1e-9)
    eu=sign*(sign*t+s_*lam); var=np.maximum(s2*(1+a*lam-lam*lam),s2*1e-3); Xc=X+Sn/s2[:,None]*(eu-t)[:,None]
    Cc=C-np.einsum('ni,nj->nij',Sn,Sn)/s2[:,None,None]*(1-var/s2)[:,None,None]; oc=o*m*np.sqrt(np.linalg.det(C)/np.maximum(np.linalg.det(Cc),1e-40)); return Xc,Cc,oc,m
take=lambda f,i:{k:v[i] for k,v in f.items()}
cat=lambda L:{k:np.concatenate([g[k] for g in L]) for k in L[0]}
def cut(f,idx,P,N,kmin=.03,trims=1):
    """split the splats idx by their planes (both halves >= kmin of the mass), then trim each half's spill once more"""
    X,C,o=get(take(f,idx)); out=[]; g=take(f,idx)
    for sg in (1.,-1.):
        Xc,Cc,oc,m=half(X,C,o,P,N,sg); 
        for _ in range(trims):
            Xc,Cc,o2,m2=half(Xc,Cc,oc,P,N,sg); oc=np.minimum(o2,.99)
        k=m>=kmin; whole=m>1-kmin; Xc[whole]=X[whole];Cc[whole]=C[whole];oc[whole]=o[whole]; h=put(take(g,k),Xc[k],Cc[k],oc[k]); h['_side']=np.full(k.sum(),sg); out.append(h)
    keep=np.ones(len(f['x']),bool); keep[idx]=False; r=take(f,keep); r['_side']=np.zeros(keep.sum()); return cat([r]+out)
def polyplane(Q,poly):
    """nearest point and outward normal of a closed 2D polygon"""
    best=np.full(len(Q),1e9); P=np.zeros((len(Q),2)); N=np.zeros((len(Q),2)); c=poly.mean(0)
    for i in range(len(poly)):
        a,b=poly[i],poly[(i+1)%len(poly)]; ab=b-a; t=np.clip(((Q-a)@ab)/(ab@ab),0,1); p=a+t[:,None]*ab; d=np.linalg.norm(Q-p,axis=1); n=np.array([ab[1],-ab[0]])/np.linalg.norm(ab); n=n if n@(a-c)>0 else -n
        k=d<best; best[k]=d[k]; P[k]=p[k]; N[k]=n
    return P,N,best
def load_fields(p):
    v=PlyData.read(str(p))['vertex'].data; return {n:np.array(v[n]) for n in v.dtype.names}
