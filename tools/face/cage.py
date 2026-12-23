"""Cage layers of the face rig and their posing."""
from facerig import *
import pickle
def icos(c,r,n=24):
    th=np.linspace(0,np.pi*.55,n//2); ph=np.linspace(0,2*np.pi,n,endpoint=False); V=[[0,0,1.]]+[[np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)] for t in th[1:] for p in ph]; F=[[0,1+i,1+(i+1)%n] for i in range(n)]
    for a in range(len(th)-2):
        for i in range(n): p,q=1+a*n+i,1+a*n+(i+1)%n; F+=[[p,p+n,q+n],[p,q+n,q]]
    return c+r*np.array(V),np.array(F)
class Cage(Rig):
    def __init__(s,O,body):
        s.b=body; s.__dict__.update(pickle.load(open(O/'rig.pkl','rb'))); lay={L['name']:L for L in layered.load_layers(S)}; s.base=[lay[k] for k in lay if k!='face']
        V,F=s.VR,s.F; of=lay['face']; W0=V.copy(); has=np.zeros(len(V),bool); has[of['bi']]=True; far=np.abs(s.off).sum(1)<1e-5; m=np.zeros_like(V); m[of['bi']]=of['V']; W0[far&has]=m[far&has]
        front=has|(np.abs(s.off).sum(1)>1e-5); fm=front[F].all(1)&~s.web&~s.eyef; reg=s.region[F].any(1); up=s.upper[F].sum(1)>=2
        s.own=[]   # (name, V, F, classes, kind, extra)
        for nm,k,c in (('face',fm,(3,31)),('lip_lo',fm&reg&~up,(24,)),('lip_up',fm&reg&up,(25,))): u,f=sub(W0,F,k); s.own.append((nm,W0[u],f,c,'skin',u))
        for k,c in (('r',29),('l',30)): v,f=icos(s.eyeC[k],.0125); s.own.append((f'eye_{k}',v,f,(c,),'eye',k))
        hc=s.b.joints_canon[s.jh].astype(float)+np.array([0,.06,.02]); v,f=icos(hc,.04); s.own.append(('deep',v,f,(0,),'head',None))
        # mouth: per-vertex jaw weight; the socket's rim follows the lips
        P=s.parts; 
        def mk(nm,ks,c):
            vs,fs,us,o=[],[],[],0
            for k in ks: v,f,u=P[k]; vs.append(v); fs.append(f+o); us.append(u); o+=len(v)
            v,f,u=np.concatenate(vs),np.concatenate(fs),np.concatenate(us); s.own.append((nm,v,f,(c,),'mouth',(s.jw[u] if nm!='teeth_lo' else np.ones(len(u)))))
        mk('mouth_lo',['teeth_lo','gum_lo'],26); s.own[-1][5][:len(P['teeth_lo'][0])]=1.; mk('mouth_up',['teeth_up','gum_up'],27); mk('socket',['socket'],28)
        v=s.own[-1][1]; nl=np.nonzero(s.region&(np.abs(V[:,1]-s.ycurve(V[:,0]))<.004)&(V[:,0]>s.x0)&(V[:,0]<s.x1))[0]
        nlu,nll=nl[s.upper[nl]],nl[~s.upper[nl]]; s.rim={}
        jw=s.own[-1][5]
        for nm,g in (('u',nlu),('l',nll)): d,i=cKDTree(V[g]).query(v,k=4); w=1/(d+1e-3); s.rim[nm]=(g[i],w/w.sum(1,keepdims=True))
        dep=s.mc[2]-(v[:,2]-0)-0; lipz=np.interp(v[:,0],s.seam[:,0],s.seam[:,2]); depth=lipz-v[:,2]; s.rimw=np.clip(1-(depth-.004)/.014,0,1)
        if (O/'own.pkl').exists(): d=pickle.load(open(O/'own.pkl','rb')); s.own=d['own']; s.sclera=d['sclera']
    def layers(s):
        fake=[L for L in s.base]; own={c for L in fake for c in L['classes']}|{c for o in s.own for c in o[3]}
        BF=s.b.faces[layered.stable_faces(s.b)]; out=[B.CageLayer('body',s.b.verts_canon,BF,[c for c in range(32) if c not in own])]
        cl=layered.cage_layers(s.b,fake)[1:]; return out+cl+[B.CageLayer(nm,V.astype(np.float32),F,c) for nm,V,F,c,_,_ in s.own]
    def pose(s,posed,gaze=None):
        """gaze [T,2] yaw,pitch (deg)"""
        base=layered.pose_layers(s.b,posed,s.base).cpu().numpy(); PV=posed.verts.cpu().numpy().astype(float); T=len(PV); canon=s.b.pose(); Rr,tr=[x.cpu().numpy().astype(float) for x in lbs.relative_transforms(posed,canon)]; parts=[base]
        Rh,th=Rr[:,s.jh],tr[:,s.jh]; out=[]
        for nm,V,F,c,kind,ex in s.own:
            if kind=='skin':
                offs=(V-s.V[ex]); w=np.clip(1-(np.linalg.norm(V-s.mc,axis=1)-.10)/.05,0,1)[:,None]
                # face: the offset turns with the head; far from it (neck) with the skin
                idx,ww=s.b._topk; idx,ww=idx[ex].cpu().numpy(),ww[ex].cpu().numpy(); Rs=np.einsum('vk,tvkij->tvij',ww,Rr[:,idx]); out.append(PV[:,ex]+np.einsum('tvij,vj->tvi',Rs,offs))
            elif kind=='eye':
                c0=s.eyeC[ex]; g=np.zeros((T,2)) if gaze is None else gaze; RG=Ro.from_euler('yx',np.stack([g[:,0],-g[:,1]],1),degrees=True).as_matrix(); v=c0+np.einsum('tij,vj->tvi',RG,V-c0); out.append(np.einsum('tij,tvj->tvi',Rh,v)+th[:,None])
            elif kind=='head': out.append(np.einsum('tij,vj->tvi',Rh,V)+th[:,None])
            else:
                hd=np.einsum('tij,vj->tvi',Rh,V)+th[:,None]; ch=s.VR[s.chin]; jl=[]
                for t in range(T): R,q=rigid(ch,PV[t,s.chin]+s.off[s.chin]@Rh[t].T); jl.append(V@R.T+q)
                p=hd+ex[None,:,None]*(np.array(jl)-hd)
                if nm=='socket':
                    D=PV+np.einsum('tij,vj->tvi',Rh,s.off)-(np.einsum('tij,vj->tvi',Rh,s.VR)+th[:,None]); lip={k:np.einsum('vk,tvkj->tvj',w,D[:,i]) for k,(i,w) in s.rim.items()}; q=hd+lip['u']*(1-ex)[None,:,None]+lip['l']*ex[None,:,None]; p=p+s.rimw[None,:,None]*(q-p)
                out.append(p)
        return np.concatenate([base]+out,1).astype(np.float32)
