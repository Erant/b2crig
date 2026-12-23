"""drive.py TRACK.npz NAME PLY : drive this subject's face from a tracked video, seen from the video's own camera"""
from cage import *
import shutil
O=E/'a'; tk=np.load(sys.argv[1]); nm_=sys.argv[2]; ply=O/sys.argv[3]; body=MHRBody(S/'mhr.npz'); c=Cage(O,body); bl=float((O/'blink.txt').read_text()); N=len(tk['expr'])
if 'ok' in tk.files: pass
e=tk['expr'].copy(); P=expr_verts(body,[{12:.5},{13:.5}]).verts.cpu().numpy(); V=body.verts_canon; side=[(np.linalg.norm(p-V,axis=1)*V[:,0]).sum()/np.linalg.norm(p-V,axis=1).sum()-c.lm[1][0] for p in P]; xr=c.lm[EYE['r']].mean(0)[0]-c.lm[1][0]; ir=0 if np.sign(side[0])==np.sign(xr) else 1
e[:,12+ir]=tk['blink'][:,0]*bl; e[:,13-ir]=tk['blink'][:,1]*bl
ex=body.expr.repeat(N,1).clone(); ex+=torch.as_tensor(e,dtype=ex.dtype,device=ex.device); posed=c.pose(body.pose(body.body0.expand(N,-1),expr=ex),gaze=tk['gaze']*[1,.0])
fi=[f'{i:04d}' for i in range(N)]; D_=O/f'drive_{nm_}'; shutil.rmtree(D_,ignore_errors=True); D_.mkdir(); B.write_cage(D_/'c.b2ccage',c.layers(),posed,fi)
Rt=tk['R']; tt=tk['t']; fr=tk['fr'] if 'fr' in tk.files else np.arange(len(Rt)); w,h=[int(x) for x in tk['wh']]; fo=float(tk['fo']); hc=body.joints_canon[c.jh].astype(float)+c.off[np.linalg.norm(c.V-body.joints_canon[c.jh],axis=1)<.13].mean(0)*0+(c.lm[:468]-np.load(E/'reg/lm.npz')['mesh'][:468]).mean(0); GL=np.diag([1.,-1,-1])
from scipy.ndimage import gaussian_filter1d
rv=np.stack([np.interp(np.arange(N),fr,x) for x in np.c_[Ro.from_matrix(Rt).as_quat()*np.sign((Ro.from_matrix(Rt).as_quat()*Ro.from_matrix(Rt[:1]).as_quat()).sum(1))[:,None],tt].T],1); rv=gaussian_filter1d(rv,1,axis=0); R=Ro.from_quat(rv[:,:4]).as_matrix(); t=rv[:,4:]
C.write_cameras(D_/'cams.json',C.Intrinsics(w,h,fo,fo,w/2,h/2),[(R[i].T@GL,hc-R[i].T@t[i]) for i in range(N)],fi); B.render(ply,D_/'cams.json',D_/'r',cage=D_/'c.b2ccage',background=(.5,.5,.5)); print('driven',N,'frames')
