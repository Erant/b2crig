"""drivecmp.py NAME : what MediaPipe reads off the actor vs off this subject's driven face (FE = its work dir). b2crunner venv"""
import os,sys,subprocess,numpy as np
from pathlib import Path
n=sys.argv[1]; E=Path(os.environ['FE']); out=E/f'drive/{n}_driven.npz'; subprocess.run([sys.executable,'-W','ignore',str(Path(__file__).with_name('vdetect.py')),str(E/f'a/drive_{n}/r'),str(out)],check=True,capture_output=True)
a,b=np.load(E/f'drive/{n}_det.npz'),np.load(out); m=min(len(a['ok']),len(b['ok'])); g=a['ok'][:m]&b['ok'][:m]; K=[str(x) for x in a['names']]
def lips(L): h=np.linalg.norm(L[:,10]-L[:,152],axis=1); return {k:100*np.linalg.norm(L[:,i]-L[:,j],axis=1)/h for k,i,j in (('lip opening',13,14),('mouth width',61,291))}
A,D=lips(a['lm'][:m][g]),lips(b['lm'][:m][g]); print(n,'frames',g.sum())
for k in A: print(f'  {k}: r {np.corrcoef(A[k],D[k])[0,1]:.2f} gain {np.polyfit(A[k],D[k],1)[0]:.2f}  (% of face height, max {A[k].max():.1f} -> {D[k].max():.1f})')
for k,v in {'blink':['eyeBlinkLeft','eyeBlinkRight'],'gaze side':['eyeLookOutLeft','eyeLookInRight'],'brow up':['browInnerUp','browOuterUpLeft','browOuterUpRight']}.items():
    x,y=[np.mean([q['bs'][:m][g][:,K.index(c)] for c in v],0) for q in (a,b)]; print(f'  {k}: '+(f'r {np.corrcoef(x,y)[0,1]:.2f}' if np.ptp(x)>.08 else 'idle'))
