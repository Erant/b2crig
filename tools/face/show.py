"""show.py TAG PLY [exprs...]: front + side contact sheet"""
from cage import *
O=E/sys.argv[1]; ply=O/sys.argv[2]; ex=sys.argv[3:] or ['neutral','jaw25','jaw50','jaw100','smile','grin','pucker','blink']; body=MHRBody(S/'mhr.npz'); c=Cage(O,body)
posed=c.pose(body.pose(body.body0.expand(len(ex),-1),expr=expr_batch(body,ex))); views={'f':(0,0),'s':(40,-5)}; names=[f'{e}_{v}' for v in views for e in ex]
B.write_cage(O/'cage.b2ccage',c.layers(),np.concatenate([posed]*2),names); K=C.Intrinsics(480,560,1500.,1500.,240.,280.); HK=C.Intrinsics(960,1120,3000.,3000.,480.,560.); T=face_target(body); C.write_cameras(O/'cams.json',K,[p for a,el in views.values() for p in C.circular_orbit(T,.65,el,1,a,0.)*len(ex)],names)
B.render(ply,O/'cams.json',O/'r',cage=O/'cage.b2ccage',background=(.5,.5,.5)); sheet(O/'r',names,len(ex),O/'sheet.png',.5)
if (E/'base/r/neutral_f.png').exists():
    a,b=[cv2.imread(str(p/'r/neutral_f.png'))[:,:,:3].astype(float) for p in (E/'base',O)]; print('neutral PSNR vs delivered (front) %.1f dB'%(10*np.log10(255**2/((a-b)**2).mean())), 'mouth box %.1f'%(10*np.log10(255**2/((a-b)[290:370,160:320]**2).mean())),'eyes %.1f'%(10*np.log10(255**2/((a-b)[140:200,110:350]**2).mean())))
