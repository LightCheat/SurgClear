"""Geometry-only fixtures, no sign-in or model calls."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from backfill import build, envelope
from viewer_mesh import finish

def block(folder, n, kind, x0, x1, y0, y1, z0, z1):
    v = np.array([[x,y,z] for z in [z0,z1] for x,y in
        [(x0,y0),(x1,y0),(x1,y1),(x0,y1)]],dtype='f')
    f = np.array([[0,1,2],[2,3,0],[4,6,5],[4,7,6]]+
        [tri for i in range(4) for j in [(i+1)%4]
         for tri in [[i,i+4,j+4],[i,j+4,j]]],dtype='i')
    np.savez(folder/f'{n:02}.npz',v=v,f=f,col=np.ones_like(v),kind=kind)

def test_support_topology_and_open_recess(tmp_path):
    block(tmp_path,1,'bed',0,1280,0,960,-168,-90)
    for i,x in enumerate([80,720],2):
        block(tmp_path,i,'fat',x,x+480,100,840,35,117)
    v,f,col=build(tmp_path,5)
    assert v.shape==col.shape and (0<=col).all() and (col<=1).all()
    edges=f[:,[0,1,1,2,2,0]].reshape(-1,2).astype('int64')
    a,b=edges.T
    assert len(np.unique(a*len(v)+b))==len(edges)
    assert np.array_equal(np.sort(a*len(v)+b),np.sort(b*len(v)+a))
    # Outward after Blender's Y reflection.
    tri=v[f]
    assert (tri[:,0]*np.cross(tri[:,1],tri[:,2])).sum()<0
    lo,hi=envelope(v,f,5,(283,219))
    assert np.all(hi[135:148,:]==-np.inf)
    for x in [320,960]:
        u,w=round((x+64)/5),round((480+64)/5)
        assert -168 < lo[u,w] < -90 < 35 < hi[u,w] < 117

def test_skip_and_switch(tmp_path):
    folder=tmp_path/'shapes'
    folder.mkdir()
    block(folder,1,'fold',260,950,195,765,55,145)
    assert build(folder,7) is None
    block(folder,2,'bed',0,1280,0,960,-180,68)
    assert build(folder,7) is None
    block(folder,2,'bed',0,1280,0,960,-210,-120)
    original={p:p.read_bytes() for p in folder.glob('*.npz')}
    finish(folder,tmp_path,dict(ratio=4/3,pitch=6))
    floating=(tmp_path/'preview.bin').read_bytes()
    assert not (folder/'support.npz').exists()
    cfg=dict(ratio=4/3,pitch=6,fillGaps=True)
    finish(folder,tmp_path,cfg)
    assert (folder/'support.npz').is_file()
    size=(tmp_path/'preview.bin').stat().st_size
    finish(folder,tmp_path,dict(cfg,fillGaps=False))
    assert not (folder/'support.npz').exists()
    assert size>(tmp_path/'preview.bin').stat().st_size
    assert floating==(tmp_path/'preview.bin').read_bytes()
    assert all(file.read_bytes()==before for file,before in original.items())
    finish(folder,tmp_path,dict(cfg,trial=True))
    assert not (folder/'support.npz').exists()

