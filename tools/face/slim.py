"""slim.py TAG: fixed-budget version of the face rig. Teacher = the dense rig; student = originals + merged seeds, head region
fitted photometrically to neutral views all round (delivered splat) + posed expressions (teacher), count fixed. -> <tag>/slim_<pct>[m].ply"""
from cage import *
import shutil,time
O=E/sys.argv[1]; pcts=[float(x) for x in (sys.argv[2:] or ['0','5','10'])]; IT=int(os.environ.get('IT','5000'))
body=MHRBody(S/'mhr.npz'); c=Cage(O,body); g=load_fields(O/'final.ply'); an=load_fields(O/'dropped.ply')['an']>0; dl=load_fields(W/'run/ply/scene.ply'); dl['seg_label']=np.rint(dl['seg_label']); n0=len(dl['x']); D_=O/'slim'; shutil.rmtree(D_,ignore_errors=True); D_.mkdir()
head=lambda f:(f['y']>c.mc[1]-.085)&(np.linalg.norm(np.stack([f[k] for k in 'xyz'],1)-(c.mc+[0,.05,-.07]),axis=1)<.24)
hg,hd=head(g),head(dl); keys=[k for k in dl]; sub=lambda f,i:{k:f[k][i] for k in keys}
write_ply(D_/'teacher.ply',sub(g,hg)); write_ply(D_/'deliv.ply',sub(dl,hd)); rest=sub(g,~hg); print('head: delivered',hd.sum(),'teacher',hg.sum(),'of which seeds',(an&hg).sum())
bl=float((O/'blink.txt').read_text())
def rexpr(n,seed):
    r=np.random.default_rng(seed); L=[{12:bl,13:bl},{24:1.},{24:.5},{32:.8,33:.8,24:.1},{70:.8,71:.8,24:.15},{56:.8,57:.8,24:.2}] if seed==0 else []
    while len(L)<n:
        e={}; 
        if r.random()<.8: e[24]=r.uniform(.05,.9)
        k=r.choice([32,70,56,0]); a=r.uniform(.2,.8); 
        if k: e[k]=a; e[k+1]=a
        if r.random()<.35: b=r.uniform(.4,1)*bl; e[12]=e[13]=b
        L.append(e)
    return L
def poses_for(L,seed):
    r=np.random.default_rng(seed+9); return c.pose(expr_verts(body,L),gaze=np.where(r.random((len(L),1))<.6,r.uniform(-14,14,(len(L),2))*[1,.4],0))
tr=rexpr(26,0); te=rexpr(8,77); names=[f't{i:02d}' for i in range(len(tr))]; Ptr=poses_for(tr,0); B.write_cage(D_/'tr.b2ccage',c.layers(),Ptr,names); tn=[f'e{i}' for i in range(len(te))]; Pte=poses_for(te,77)
# ---- views: (name, pose, fx)
WH=(512,640); ctr=c.mc+[0,.045,-.04]; r=np.random.default_rng(1); V=[]
for i,(a,e) in enumerate([(a,e) for e in (-20,10,40) for a in range(0,360,24)]): V.append((f'n{i:03d}',C.circular_orbit(ctr,.9,e,1,float(a+e),0.)[0],1300,None))
for i in range(12): V.append((f'nf{i:02d}',C.circular_orbit(ctr,.9,float(r.uniform(-15,20)),1,float(-55+10*i),0.)[0],1900,None))
for n in names:
    for j in range(7): V.append((f'{n}@{j}',C.circular_orbit(ctr,.9,float(r.uniform(-20,25)),1,float(np.clip(r.normal(0,32),-75,75)),0.)[0],(1900,1900,1300,1900,700,1900,1300)[j],n))
ds=D_/'ds'; (ds/'images').mkdir(parents=True); fxs=sorted({v[2] for v in V}); GL=np.diag([1.,-1,-1]); L=[]
def rgba(p):
    im=cv2.imread(str(p),-1).astype(np.float32); al=im[:,:,3:]/255; return np.dstack([np.where(al>0,np.minimum(im[:,:,:3]/np.maximum(al,1e-6),255),0),im[:,:,3:]])
for fx in fxs:
    K=C.Intrinsics(*WH,float(fx),float(fx),WH[0]/2,WH[1]/2)
    for kind,ply in (('n','deliv'),('t','teacher')):
        vs=[v for v in V if v[2]==fx and (v[3] is None)==(kind=='n')]
        if not vs: continue
        o=D_/f'r{kind}{fx}'; C.write_cameras(o.with_suffix('.json'),K,[v[1] for v in vs],[v[0] for v in vs])
        if kind=='t': B.write_cage(D_/'v.b2ccage',c.layers(),Ptr[[names.index(v[3]) for v in vs]],[v[0] for v in vs])
        cmd=[str(B.B2CTRAIN),'render','--splat',str(D_/f'{ply}.ply'),'--cameras',str(o.with_suffix('.json')),'--output-dir',str(o),'--background','0,0,0']+(['--cage',str(D_/'v.b2ccage')] if kind=='t' else []); q=subprocess.run(cmd,capture_output=True,text=True); assert q.returncode==0,q.stderr[-800:]
        for v in vs: cv2.imwrite(str(ds/'images'/f'{v[0]}.png'),(rgba(o/f'{v[0]}.png')+.5).clip(0,255).astype(np.uint8))
for i,(n,(R,p),fx,_) in enumerate(V): Rw=(np.asarray(R)@GL).T; t=-Rw@p; q=Ro.from_matrix(Rw).as_quat(); L.append(f"{i+1} {q[3]} {q[0]} {q[1]} {q[2]} {t[0]} {t[1]} {t[2]} {fxs.index(fx)+1} {n}.png\n\n")
(ds/'cameras.txt').write_text(''.join(f'{i+1} PINHOLE {WH[0]} {WH[1]} {fx} {fx} {WH[0]/2} {WH[1]/2}\n' for i,fx in enumerate(fxs))); (ds/'images.txt').write_text(''.join(L)); (ds/'points3D.txt').write_text(''); print('views',len(V))
for pc in pcts:
    # budget over the delivered count: seeds merged to it, the head's own splats as they are
    N=int(n0*(1+pc/100))-(~hg).sum(); orig=sub(g,hg&~an); m=N-len(orig['x']); k=max(m,9000); write_ply(D_/'seeds.ply',sub(g,hg&an))
    subprocess.run([str(B.B2CTRAIN),'lod-merge','--splat',str(D_/'seeds.ply'),'--count',str(k),'--out',str(D_/'m.ply'),'--cage',str(D_/'tr.b2ccage')],check=True,capture_output=True); ms=load_fields(D_/'m.ply'); 
    if k>m:   # nothing left for the seeds: thin the head's own splats
        write_ply(D_/'o.ply',orig); subprocess.run([str(B.B2CTRAIN),'lod-merge','--splat',str(D_/'o.ply'),'--count',str(N-k),'--out',str(D_/'o2.ply'),'--cage',str(D_/'tr.b2ccage')],check=True,capture_output=True); orig=load_fields(D_/'o2.ply')
    init={q:np.concatenate([orig[q],ms[q]]) for q in keys if q in ms and q in orig}; r2={q:rest[q] for q in init}; write_ply(ds/'init.ply',init); write_ply(O/f'slim_{pc:g}m.ply',cat([init,r2])); t0=time.time()
    q=subprocess.run([str(B.B2CTRAIN),str(ds),'--total-train-iters',str(IT),'--export-path',str(D_),'--export-name','out.ply','--export-every',str(IT),'--sh-degree','3','--cage',str(D_/'tr.b2ccage'),'--cage-max-growth','1.15','--growth-stop-iter','0','--split-at-screen-size','0','--max-splats',str(len(init['x'])),'--mean-noise-weight','0','--background-color','.5,.5,.5','--background-noise-strength','.5'],stdout=open(D_/'train.log','w'),stderr=subprocess.STDOUT); assert q.returncode==0,open(D_/'train.log').read()[-1500:]
    out=load_fields(D_/'out.ply'); print(f'+{pc:g}%: init',len(init['x']),'seeds',k,'-> out',len(out['x']),'has labels','seg_label' in out,'fit s',round(time.time()-t0),'total',len(out['x'])+len(rest['x']),f"({100*((len(out['x'])+len(rest['x']))/n0-1):+.1f} %)")
    if 'seg_label' in out: print('   labels 24..31',[int((np.rint(out['seg_label'])==l).sum()) for l in range(24,32)]); r2={q:rest[q] for q in rest if q in out}; write_ply(O/f'slim_{pc:g}.ply',cat([{q:out[q] for q in r2},r2]))
# ---- held-out expressions, three face heights
B.write_cage(D_/'te.b2ccage',c.layers(),np.concatenate([Pte]*2),[f'{n}_{v}' for v in 'fs' for n in tn]); fh=np.linalg.norm(c.lm[10]-c.lm[152]); arms=['final']+[f'slim_{p:g}{s}' for p in pcts for s in ('m','')]; res={}
for px in (100,200,400):
    f_=px*.9/fh; w=int(px*1.4)//2*2; h=int(px*1.6)//2*2; C.write_cameras(D_/f'te{px}.json',C.Intrinsics(w,h,f_,f_,w/2,h/2),[p for a in (0,35) for p in C.circular_orbit(ctr,.9,0,1,float(a),0.)*len(tn)],[f'{n}_{v}' for v in 'fs' for n in tn])
    for a in arms: B.render(O/f'{a}.ply',D_/f'te{px}.json',D_/f'te{px}_{a}',cage=D_/'te.b2ccage',background=(.5,.5,.5)); res[a,px]=np.stack([cv2.imread(str(D_/f'te{px}_{a}/{n}_{v}.png'))[:,:,:3].astype(float) for v in 'fs' for n in tn])
def boxes(px):
    w,h=int(px*1.4)//2*2,int(px*1.6)//2*2; f_=px*.9/fh; o=[]
    for P,rw,ru,rd in ((c.mc,.034,.018,.036),((c.lm[EYE['r']].mean(0)+c.lm[EYE['l']].mean(0))/2,.055,.014,.014)): x,y=w/2+f_*(P[0]-ctr[0])/.86,h/2-f_*(P[1]-ctr[1])/.86; q=f_/.86; o.append((slice(int(y-ru*q),int(y+rd*q)+1),slice(int(x-rw*q),int(x+rw*q)+1)))
    return o
res['old rig (delivered splat)',0]=None; lay=layered.load_layers(S); B.write_cage(D_/'old.b2ccage',layered.cage_layers(body,lay),np.concatenate([layered.pose_layers(body,expr_verts(body,te),lay).cpu().numpy()]*2),[f'{n}_{v}' for v in 'fs' for n in tn])
for px in (100,200,400): B.render(W/'run/ply/scene.ply',D_/f'te{px}.json',D_/f'te{px}_old',cage=D_/'old.b2ccage',background=(.5,.5,.5)); res['old',px]=np.stack([cv2.imread(str(D_/f'te{px}_old/{n}_{v}.png'))[:,:,:3].astype(float) for v in 'fs' for n in tn])
ps=lambda a,b:10*np.log10(255**2/((a-b)**2).mean())
for a in arms[1:]+['old']: print(f'{a:10s}','front mouth/eyes dB vs dense, unseen expr:',' | '.join(f'{px}px '+'/'.join(f"{ps(res[a,px][:8][(slice(None),)+bx],res['final',px][:8][(slice(None),)+bx]):.1f}" for bx in boxes(px)) for px in (100,200,400)))
for px in (200,400): cv2.imwrite(str(O/f'slim{px}.png'),np.vstack([np.hstack([res[a,px][i] for i in (0,1,2,3,12,13)]) for a in arms if not a.endswith('m')]))
