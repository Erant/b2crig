"""clip.py TAG : 9 s of speech-like visemes, blinks, gaze, smile; old rig | new rig. -> E/<tag>/clip.mp4"""
from cage import *
import shutil,time
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import gaussian_filter1d
O=E/sys.argv[1]; body=MHRBody(S/'mhr.npz'); c=Cage(O,body); FPS=30; N=270; rng=np.random.default_rng(3)
VIS={'rest':{}, 'aa':{24:.62}, 'eh':{24:.38,32:.25,33:.25}, 'ee':{24:.14,70:.6,71:.6}, 'oo':{24:.22,56:.75,57:.75}, 'oh':{24:.48,56:.45,57:.45}, 'mm':{24:-.02}, 'ss':{24:.07,70:.4,71:.4}, 'll':{24:.28}}
seq='mm eh ll oh rest | aa ss ee mm oo | rest | ss eh ll aa mm oh rest | ee ll oo ss aa mm rest'.replace('|','rest').split()
A=np.zeros((N,72)); t=12
while seq and t<195:
    v=seq.pop(0); d=int(rng.integers(4,8)); 
    for k,a in VIS[v].items(): A[t:t+d,k]=a*rng.uniform(.8,1.1)
    t+=d
A[205:255,[32,33]]=.75; A[215:245,[70,71]]=.35; A[215:245,24]=.10; A=gaussian_filter1d(A,1.7,axis=0)
br=gaussian_filter1d(np.where((np.arange(N)//45)%3==1,.35,0),6); A[:,0]+=br; A[:,1]+=br
for b in (20,76,131,190,248): 
    for i,w in enumerate(np.array((.32,.79,1,1,.74,.46,.23,.07))*float((O/'blink.txt').read_text())): A[b+i,[12,13]]=np.maximum(A[b+i,[12,13]],w)
g=np.zeros((N,2)); g[60:110]=[16,2]; g[110:150]=[-15,-3]; g[150:180]=[0,8]; g=gaussian_filter1d(g,1.2,axis=0)
ex=body.expr.repeat(N,1).clone(); ex[:,:72]+=torch.as_tensor(A,dtype=ex.dtype,device=ex.device); pd=body.pose(body.body0.expand(N,-1),expr=ex)
az=np.concatenate([np.zeros(60),38*np.sin(np.linspace(0,2*np.pi,150)),np.zeros(60)]); K=C.Intrinsics(720,880,2250.,2250.,360.,440.); T_=face_target(body); nm=[f'{i:04d}' for i in range(N)]
P=O/'clip'; shutil.rmtree(P,ignore_errors=True); P.mkdir(); C.write_cameras(P/'cams.json',K,[C.circular_orbit(T_,.65,0,1,float(a),0.)[0] for a in az],nm)
lay=layered.load_layers(S); B.write_cage(P/'new.b2ccage',c.layers(),c.pose(pd,gaze=g),nm); B.write_cage(P/'old.b2ccage',layered.cage_layers(body,lay),layered.pose_layers(body,pd,lay).cpu().numpy(),nm)
t0=time.time()
for w,ply in (('old',W/'run/ply/scene.ply'),('new',O/'final.ply')): B.render(ply,P/'cams.json',P/w,cage=P/f'{w}.b2ccage',background=(.5,.5,.5)); print(w,'render s',round(time.time()-t0,1)); t0=time.time()
np.savez(P/'cmd.npz',A=A,g=g,az=az)
subprocess.run(['ffmpeg','-y','-loglevel','error','-framerate','30','-i',str(P/'old/%04d.png'),'-framerate','30','-i',str(P/'new/%04d.png'),'-filter_complex',"[0]format=rgb24,drawtext=text='old rig':x=14:y=14:fontsize=26:fontcolor=white[a];[1]format=rgb24,drawtext=text='new, no Wan':x=14:y=14:fontsize=26:fontcolor=white[b];[a][b]hstack",'-c:v','libx264','-crf','16','-pix_fmt','yuv420p',str(O/'clip.mp4')],check=True)
s=[16,30,45,70,78,90,120,140,165,180,193,230]; cv2.imwrite(str(O/'clip.png'),np.vstack([np.hstack([cv2.resize(cv2.imread(str(P/w/f'{i:04d}.png'))[60:760,90:630,:3],(300,389),interpolation=cv2.INTER_AREA) for i in s[k:k+6]]) for k in (0,6) for w in ('old','new')]))
