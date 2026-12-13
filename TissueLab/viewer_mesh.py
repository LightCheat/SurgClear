"""Build the web viewer's coarse proxy directly from closed volumes."""
import numpy as np
from pathlib import Path

def finish(folder,root,config):
    # One source for both the simplified WebGL model and the Blender file.
    path=Path(folder)/'support.npz'
    path.unlink(missing_ok=True)
    if config.get('fillGaps') and not config.get('trial'):
        from backfill import build
        result=build(folder,config['pitch'])
        if result is not None:
            v,f,col=result
            np.savez(path,v=v,f=f,col=col,kind='support')
    pack(folder,root/'preview.bin',config['ratio'])

def pack(folder,filename,ratio):
    parts=[]
    sx=min(1.,ratio*.75)
    sy=sx*4/(3*ratio)
    offset=0
    for path in sorted(Path(folder).glob('*.npz')):
        with np.load(path) as d:
            p=d['v'].copy()
            p[:,0]=(p[:,0]-640)*sx
            p[:,1]=(480-p[:,1])*sy
            p[:,2]=np.where(p[:,2]<-178,-178+(p[:,2]+178)*.55,p[:,2])
            p[:,:2]*=1-p[:,2:]/1680.
            cells=np.floor((p+2048)/13).astype('i')
            _,ix=np.unique(cells@np.array([1,512,512*512]),return_inverse=True)
            ix=ix.ravel()
            v=np.column_stack([np.bincount(ix,weights=c) for c in np.c_[p,d['col']].T])/np.bincount(ix)[:,None]
            f=ix[d['f']]
        i,j,k=f.T
        f=f[(i!=j)&(j!=k)&(i!=k)]
        t=v[f,:3]
        normals=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0])
        n=np.zeros_like(v[:,:3])
        for col in f.T:np.add.at(n,col,normals)
        n/=np.maximum(.01,np.linalg.norm(n,axis=1,keepdims=True))
        parts.append((np.c_[v[:,:3]/800,n,v[:,3:]],f+offset))
        offset+=len(v)
    with Path(filename).open('wb') as file:
        np.array([offset],dtype='<u4').tofile(file)
        np.concatenate([p[0] for p in parts]).astype('<f4').tofile(file)
        np.concatenate([p[1] for p in parts]).astype('<u4').tofile(file)

