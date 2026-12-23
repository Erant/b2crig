"""rest pose vs the DELIVERED splat all round the head; small sizes against a downsampled 800 px reference"""
from cage import *
O=E/'a'; body=MHRBody(S/'mhr.npz'); c=Cage(O,body); D_=O/'slim'; ctr=c.mc+[0,.045,-.04]; fh=np.linalg.norm(c.lm[10]-c.lm[152]); az=list(range(0,360,30)); nm=[f'a{a}' for a in az]; ps=lambda a,b:10*np.log10(255**2/((a-b)**2).mean()); arms=['final']+sorted(p.stem for p in O.glob('slim_*.ply') if not p.stem.endswith('m'))
def rd(ply,px,tag,cage=None,names=nm,azs=az):
    f_=px*.9/fh; w,h=int(px*1.4)//4*4,int(px*1.6)//4*4; C.write_cameras(D_/'c.json',C.Intrinsics(w,h,f_,f_,w/2,h/2),[C.circular_orbit(ctr,.9,0,1,float(a),0.)[0] for a in azs],names); B.render(ply,D_/'c.json',D_/tag,cage=cage,background=(.5,.5,.5)); return np.stack([cv2.imread(str(D_/tag/f'{n}.png'))[:,:,:3].astype(float) for n in names])
base=rd(W/'run/ply/scene.ply',400,'cb')
for a in arms: x=rd(O/f'{a}.ply',400,'cx'); print(f'{a:9s} rest pose vs delivered, 400px: front(0,30,330) {ps(x[[0,1,11]],base[[0,1,11]]):.1f} | sides {ps(x[[2,3,4,8,9,10]],base[[2,3,4,8,9,10]]):.1f} | back {ps(x[[5,6,7]],base[[5,6,7]]):.1f}')
tn=[f'e{i}_{v}' for v in 'fs' for i in range(8)]; A2=[0]*8+[35]*8; ref=rd(O/'final.ply',800,'hi',D_/'te.b2ccage',tn,A2)
for px in (100,200):
    k=800//px; r=np.stack([cv2.resize(i[:i.shape[0]//k*k,:i.shape[1]//k*k],None,fx=1/k,fy=1/k,interpolation=cv2.INTER_AREA) for i in ref]); 
    for a in arms: x=rd(O/f'{a}.ply',px,'lo',D_/'te.b2ccage',tn,A2); hh,ww=min(x.shape[1],r.shape[1]),min(x.shape[2],r.shape[2]); print(f'  {px}px expressions vs downsampled 800px dense: {a:9s} {ps(x[:,:hh,:ww],r[:,:hh,:ww]):.1f}')
