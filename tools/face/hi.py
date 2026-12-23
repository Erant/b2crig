"""hi.py TAG ply label exprs..: high-res eye strip and mouth strip"""
from cage import *
import os
O=E/sys.argv[1]; ex=sys.argv[3:]; body=MHRBody(S/'mhr.npz'); _a=float((O/'blink.txt').read_text()) if (O/'blink.txt').exists() else 1.08; EXPR['blink']={12:_a,13:_a}; c=Cage(O,body); posed=c.pose(body.pose(body.body0.expand(len(ex),-1),expr=expr_batch(body,ex)))
B.write_cage(O/'hi.b2ccage',c.layers(),np.concatenate([posed]*2),[f'{e}_{v}' for v in 'em' for e in ex]); K=C.Intrinsics(900,330,5200.,5200.,450.,165.); ey=(c.lm[EYE['r']].mean(0)+c.lm[EYE['l']].mean(0))/2
C.write_cameras(O/'hi.json',K,[p for t in (ey,c.mc) for p in C.circular_orbit(t,.7,0,1,float(os.environ.get('AZ','0')),0.)*len(ex)],[f'{e}_{v}' for v in 'em' for e in ex]); B.render(O/sys.argv[2],O/'hi.json',O/'hi',cage=O/'hi.b2ccage',background=(.5,.5,.5))
rows=[]
subprocess.run([str(B.B2CTRAIN),'render','--splat',str(W/'run/ply/scene.ply'),'--cameras',str(O/'hi.json'),'--output-dir',str(O/'hi0')],check=True,capture_output=True)
R=lambda p:cv2.imread(str(p))[:,:,:3]
rows=[np.hstack([R(O/f'hi0/{ex[0]}_{v}.png') for v in 'em'])]+[np.hstack([R(O/f'hi/{e}_{v}.png') for v in 'em']) for e in ex]; cv2.imwrite(str(O/os.environ.get('OUT','hi.png')),np.vstack(rows))
