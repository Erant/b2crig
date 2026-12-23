"""Splat renders + camera list for landmark registration."""
from common import *
body=MHRBody(S/'mhr.npz'); T=face_target(body)+np.array([0,.03,0.])
views=[(a,e) for e in (-12,0,12) for a in (-30,-15,0,15,30)]
K=C.Intrinsics(1024,1024,2600.,2600.,512.,512.); poses=[C.circular_orbit(T,.8,e,1,a,0.)[0] for a,e in views]; names=[f'v{i:02d}' for i in range(len(views))]
C.write_cameras(E/'reg/cams.json',K,poses,names); B.render(W/'run/ply/scene.ply',E/'reg/cams.json',E/'reg/splat',background=(.5,.5,.5))
np.savez(E/'reg/mesh.npz',V=body.verts_canon,F=body.faces)
