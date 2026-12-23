"""mhr.npz for a run whose glb is unreadable: MHR parameters fitted to the refit body mesh (same topology)."""
import os,sys,json,glob,time,numpy as np,torch,warnings; warnings.filterwarnings('ignore')
from pathlib import Path; from plyfile import PlyData
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
R=Path(os.environ['RUN']); W=Path(os.environ['FE'])/'work'; S=W/'subject'
(W/'subjects.json').write_text(json.dumps({'subject':str(W/'run')}))
tpl=np.load(os.environ.get('MHR_TEMPLATE',ROOT/'work/416580/mhr.npz'))   ; print({k:tpl[k].shape for k in tpl.files})
v=PlyData.read(str(R/'debug/body_refit/mesh_refit.ply')); T=np.stack([v['vertex'][k] for k in 'xyz'],1).astype(np.float32); F=np.stack(v['face']['vertex_indices'])
assert (F==tpl['faces']).all(); print('bbox',T.min(0),T.max(0))
model=glob.glob(os.environ.get('HF_HUB_CACHE',os.path.expanduser('~/.cache/huggingface/hub'))+'/models--facebook--sam-3d-body-dinov3/snapshots/*/assets/mhr_model.pt')[0]
m=torch.jit.load(model,map_location='cuda').eval()
flip=np.diag([1.,-1.,-1.]); Tg=torch.tensor(T).cuda()
FL=torch.tensor(flip,dtype=torch.float32).cuda()
p=torch.tensor(tpl['model_params']).cuda()[None].clone(); sh=torch.zeros(1,45).cuda(); ex=torch.zeros(1,72).cuda()
# R chosen so that world = raw*100^-1*flip (upright start checked by the fit), offset t from centroids
def fwd(p,sh,ex): return m(sh,p,ex)[0][0]/100@FL
with torch.no_grad():
    X=fwd(p,sh,ex); a=X-X.mean(0); b=Tg-Tg.mean(0); U,_,Vt=torch.linalg.svd(b.T@a); D=torch.diag(torch.tensor([1,1,torch.det(U@Vt).sign()]).cuda()); Rw=U@D@Vt; t=Tg.mean(0)-Rw@X.mean(0)
theta=[p,sh,ex]; n=[204,45,72]; x=torch.cat([p[0],sh[0],ex[0]]).double()
reg=torch.cat([torch.full((204,),1e-3),torch.full((45,),1e-3),torch.full((72,),1e-2)]).double().cuda()*1e-2
sub=torch.arange(0,len(T),1).cuda()
def res(x):
    x=x.float(); return ((fwd(x[None,:204],x[None,204:249],x[None,249:])@Rw.T+t)-Tg).reshape(-1)
x0=x.clone(); x0[204:]=0
t0=time.time(); lam=1e-4
r=res(x); 
for it in range(160):
    # finite differences, batched: the torchscript forward is cheap
    eps=torch.cat([torch.full((204,),1e-3),torch.full((45,),1e-2),torch.full((72,),1e-2)]).cuda()
    J=[]
    for i0 in range(0,321,32):
        i=torch.arange(i0,min(i0+32,321)).cuda(); XB=x.float()[None].repeat(len(i),1); XB[torch.arange(len(i)),i]+=eps[i]
        XM=x.float()[None].repeat(len(i),1); XM[torch.arange(len(i)),i]-=eps[i]
        with torch.no_grad(): P,M=(m(q[:,204:249],q[:,:204],q[:,249:])[0]/100@FL@Rw.T for q in (XB,XM))
        J.append(((P-M)/(2*eps[i])[:,None,None]).reshape(len(i),-1).double())
    J=torch.cat(J).T; A=J.T@J+torch.diag(reg)+lam*torch.diag((J*J).sum(0)+1e-9); g=J.T@r.double()+reg*(x-x0)
    dx=torch.linalg.solve(A,-g); xn=x+dx
    with torch.no_grad(): rn=res(xn)
    if rn.norm()<r.norm(): x,r,lam=xn,rn,lam*.2; 
    else: lam*=8
    e=r.reshape(-1,3).norm(dim=1)
    if it%20==0: print(it,'max mm %.3f mean %.3f lam %.1e  t %.0f'%(1e3*e.max(),1e3*e.mean(),lam,time.time()-t0),flush=True)
    if e.max()<2e-5: break
x=x.float(); Rn=Rw.cpu().numpy().astype(float)
np.savez(S/'tmp.npz',**{k:tpl[k] for k in tpl.files if k not in('model_params','shape_params','expr_params','wfr_scale','wfr_rotation','wfr_translation','flip','verts_world','joints_world','mhr_model')},
  model_params=x[:204].cpu().numpy(),shape_params=x[204:249].cpu().numpy(),expr_params=x[249:].cpu().numpy(),wfr_scale=1.0,wfr_rotation=Rn,wfr_translation=t.cpu().numpy().astype(float),flip=np.diag(flip),verts_world=T,joints_world=np.zeros((127,3),np.float32),mhr_model=model)
from b2crig.rig.mhr import MHRBody
b=MHRBody(S/'tmp.npz'); P=b.pose(); print('replay max mm',1e3*float((P.verts[0]-Tg).norm(dim=1).max()),'expr max',float(b.expr.abs().max()),'shape max',float(b.shape.abs().max()))
d=dict(np.load(S/'tmp.npz')); d['joints_world']=P.joints[0].cpu().numpy(); d['verts_world']=P.verts[0].cpu().numpy(); np.savez(S/'mhr.npz',**d); (S/'tmp.npz').unlink()
from b2crig.rig.layered import stable_faces
sf=stable_faces(MHRBody(S/'mhr.npz')); np.save(S/'stable_faces.npy',sf); print('stable',sf.sum(),len(sf))
