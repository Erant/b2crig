"""blink.py TAG: smallest blink amplitude at which no eyeball shows in the finished splat (eyeballs painted green)"""
from cage import *
O=E/sys.argv[1]; body=MHRBody(S/'mhr.npz'); c=Cage(O,body); f=load_fields(O/'final.ply'); e=np.isin(f['seg_label'],(29,30))
for k in f:
    if k.startswith('f_rest'): f[k][e]=0
for j,v in enumerate((0,1.,0)): f[f'f_dc_{j}'][e]=(v-.5)/C0
write_ply(O/'_g.ply',f); am=np.round(np.r_[0,np.arange(.9,1.71,.1)],2); P=c.pose(expr_verts(body,[{12:a,13:a} for a in am])); az=(-25,0,25); nm=[f'b{i}_{a}' for a in range(3) for i in range(len(am))]
B.write_cage(O/'_g.b2ccage',c.layers(),np.concatenate([P]*3),nm); K=C.Intrinsics(700,260,4000.,4000.,350.,130.); t=(c.lm[EYE['r']].mean(0)+c.lm[EYE['l']].mean(0))/2; C.write_cameras(O/'_g.json',K,[p for a in az for p in C.circular_orbit(t,.7,0,1,a,0.)*len(am)],nm); B.render(O/'_g.ply',O/'_g.json',O/'_g',cage=O/'_g.b2ccage',background=(.5,.5,.5))
def n(k): im=cv2.imread(str(O/'_g'/f'{k}.png'))[:,:,:3].astype(float); return (im[:,:,1]-np.maximum(im[:,:,0],im[:,:,2])).clip(0).sum()/255
g=np.array([[n(f'b{i}_{a}') for i in range(len(am))] for a in range(3)]).sum(0); g=100*g/g[0]; m=g[1:].min(); a=am[1:][np.nonzero(g[1:]<=max(m*1.25,m+.3))[0][0]]
print('blink: eyeball still visible %',dict(zip(am[1:].tolist(),g[1:].round(1).tolist())),'->',a); (O/'blink.txt').write_text(str(float(a))); (O/'_g.ply').unlink(); (O/'_g.b2ccage').unlink()
