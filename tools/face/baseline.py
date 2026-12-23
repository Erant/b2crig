from common import *
body=MHRBody(S/'mhr.npz'); lay=layered.load_layers(S); ex=['neutral','jaw25','jaw50','jaw100','smile','grin','pucker','blink']
views={'f':(0,0),'s':(40,-5)}
posed=layered.pose_layers(body,body.pose(body.body0.expand(len(ex),-1),expr=expr_batch(body,ex)),lay).cpu().numpy()
names=[f'{e}_{v}' for v in views for e in ex]; O=E/'base'; O.mkdir(exist_ok=True)
B.write_cage(O/'cage.b2ccage',layered.cage_layers(body,lay),np.concatenate([posed]*len(views)),names)
K=C.Intrinsics(480,560,1500.,1500.,240.,280.); T=face_target(body); T[1]-=.0
poses=[p for v,(a,el) in views.items() for p in C.circular_orbit(T,.65,el,1,a,0.)*len(ex)]
C.write_cameras(O/'cams.json',K,poses,names); B.render(W/'run/ply/scene.ply',O/'cams.json',O/'r',cage=O/'cage.b2ccage',background=(.5,.5,.5))
sheet(O/'r',names,8,O/'sheet.png',.5)
