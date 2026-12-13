import numpy as np, scipy.ndimage as di, sys, os, time, math, json, random
from scipy.interpolate import CubicSpline, PchipInterpolator, CubicHermiteSpline
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from skimage.measure import marching_cubes
from pathlib import Path
from functools import lru_cache
from math import sin,cos,radians
root=Path(sys.argv[1])
target=root/'shapes'
target.mkdir(exist_ok=True)
config=json.loads((root/'config.json').read_text(encoding='utf-8'))
pitch=config['pitch']
t0=time.time()
def msg(*args):print(round(time.time()-t0,1),*args,flush=True)
def clip(x): return np.clip(x,0,1)
def smooth(a,b,k):
    if k<0.1:return np.maximum(a,b)
    return np.maximum(a,b)+.25/k*np.maximum(k-np.abs(a-b),0)**2
def spline(arr,step=14):
    arr=np.asarray(arr,float)
    ss=np.r_[0,np.cumsum(np.linalg.norm(np.diff(arr[:,:3],axis=0),axis=1))]
    return CubicSpline(ss,arr,bc_type='natural')(np.linspace(0,ss[-1],int(np.ceil(ss[-1]/step))+1))
@lru_cache(100)
def cube(seed):return np.random.default_rng(seed).normal(0,1,(64,64,64)).astype('f')
def N(v,L,seed=0):
    return di.map_coordinates(cube(seed),v.T/np.asarray(L,'f').reshape(-1,1),order=3,mode='grid-wrap',prefilter=False)*2.98
def gauss(x,y,xc,yc,a,b,angle=0):
    c=cos(radians(angle));s=sin(radians(angle))
    return np.exp(-((c*(x-xc)+s*(y-yc))/a)**2-((c*(y-yc)-s*(x-xc))/b)**2)
def capsule(x,y,z,u,v):
    a,b,c,r,h=u
    dx,dy,dz,dr,dh=v-u
    X=x-a; Y=y-b; Z=z-c
    az=((r+.5*dr)/(h+.5*dh))**2
    f=clip((X*dx+Y*dy+Z*(dz*az))/(dx*dx+dy*dy+dz*dz*az+.00001))
    R=r+dr*f; H=h+dh*f
    return (1-np.sqrt(((X-dx*f)**2+(Y-dy*f)**2)/R**2+((Z-dz*f)/H)**2))*np.minimum(R,H)
class Body:
    def __init__(self,id,kind,bounds,step=1):
        self.id=id;self.kind=kind;self.step=pitch*step
        self.on=True
        if not self.on:return
        xmin,xmax,ymin,ymax,zmin,zmax=bounds
        self.base=np.array([max(-48,xmin),max(-48,ymin),zmin],dtype='f')
        stop=np.array([min(1328,xmax),min(1008,ymax),zmax],dtype='f')
        self.ax=[np.arange(l,h+self.step,self.step,dtype='f') for l,h in zip(self.base,stop)]
        self.shape=tuple(len(q) for q in self.ax)
        if math.prod(self.shape)>15000000:
            self.step*=(math.prod(self.shape)/14200000)**(1/3)
            self.ax=[np.arange(l,h+self.step,self.step,dtype='f') for l,h in zip(self.base,stop)]
            self.shape=tuple(len(q) for q in self.ax)
        self.f=np.full(self.shape,-500,dtype=np.float32)
        self.marks=[];self.lines=[];self.ridges=[];self.creases=[]
    def window(self,lo,hi):
        rng=tuple(slice(max(0,int((a-c)/self.step)), min(s,max(0,int((b-c)/self.step)+2))) for a,b,c,s in zip(lo,hi,self.base,self.shape))
        return rng, np.ix_(*[ax[s] for ax,s in zip(self.ax,rng)])
    def el(self,x,y,z,a,b,h,angle=0,k=30,subtract=False,tilt=0,slope=0):
        if not self.on:return
        c=cos(radians(angle));s=sin(radians(angle))
        rad=np.array([np.hypot(c*a,s*b),np.hypot(s*a,c*b),h+abs(tilt*a)+abs(slope*b)])+k*1.6+10
        o=np.array([x,y,z]); idx,(X,Y,Z)=self.window(o-rad,o+rad)
        U=(X-x)*c+(Y-y)*s;V=-(X-x)*s+(Y-y)*c
        d=(1-np.sqrt((U/a)**2+(V/b)**2+((Z-z-U*tilt-V*slope)/h)**2))*min(a,b,h)
        f=self.f[idx]
        f[:]=-smooth(-f,d,k) if subtract else smooth(f,d,k)
    def tube(self,path,k=22,sub=False,step=18):
        if not self.on:return
        p=spline(path,step).astype('f')
        p[:,3:]=np.clip(p[:,3:],8,215)
        span=np.maximum(p[:,3:4],p[:,4:5])
        idx,ax=self.window((p[:,:3]-span).min(0)-k-10,(p[:,:3]+span).max(0)+k+10)
        buf=np.full(self.f[idx].shape,-500,'f')
        start=np.asarray([i.start for i in idx])
        for u,v in zip(p,p[1:]):
            r=max(u[3],v[3])+k*.66+7;h=max(u[4],v[4])+k*.66+7
            sl,(x,y,z)=self.window(np.minimum(u,v)[:3]-[r,r,h],np.maximum(u,v)[:3]+[r,r,h])
            local=tuple(slice(max(0,s.start-i),max(0,s.stop-i)) for s,i in zip(sl,start))
            f=buf[local]
            if f.size:f[:]=np.maximum(f,capsule(x,y,z,u,v))
        f=self.f[idx]
        f[:]=-smooth(-f,buf,k) if sub else smooth(f,buf,k)
    def stain(self,color,*args):
        if self.on:self.marks.append((color,args))
    def ridge(self,d,*args):
        if self.on:self.ridges.append((d,args))
    def vessel(self,xy,r=2,depth=2,blue=False,strength=.75):
        if self.on:self.lines.append((xy,r,depth,blue,strength))
    def crease(self,pts,width,depth):
        if self.on:self.creases.append((pts,width,depth))
    def finish(self,warp=1):
        if not self.on:return
        # A rounded crop follows the scope aperture. All sections have a closed back.
        X,Y,_=np.ix_(*self.ax)
        a=np.abs(X-640)-620;b=np.abs(Y-480)-460
        margin=[0,31,22,18,14,24,13,12,18,26,21,17,19][int(self.id)]
        mask=(20+margin)-(np.sqrt(np.maximum(a,0)**2+np.maximum(b,0)**2)+np.minimum(np.maximum(a,b),0))
        f=self.f
        for i in range(0,len(f),40):f[i:i+40]=-smooth(-f[i:i+40],-mask[i:i+40],14)
        for a in range(3):
            for j in [0,-1]:f.swapaxes(0,a)[j]=-15
        f=di.gaussian_filter(f, sigma=max(.78,3.6/self.step),output=f,mode='nearest')
        v,faces,n,_=marching_cubes(f,level=0,allow_degenerate=False,gradient_direction='ascent')
        n=-np.stack([di.map_coordinates(np.gradient(f,axis=d),v.T,order=1) for d in range(3)],axis=1)
        n/=np.maximum(1.e-8,np.linalg.norm(n,axis=1,keepdims=True))
        del f,self.f
        v=v*self.step+self.base
        # Tangential variation and native relief on the tissue surface
        rel=clip((v[:,0]+21)/30)*clip((1301-v[:,0])/30)*clip((v[:,1]+21)/30)*clip((981-v[:,1])/30)
        tag=int(self.id)
        for i in range(3):
            v[:,i]+=rel*warp*(N(v,94,tag+i)*3.7+N(v,43,tag+3+i)*1.55)
        x,y,z=v.T
        m=rel*clip((n[:,2]+.12)*1.48)
        U=x+3.9*N(v,39,181)+.011*(y-478)*N(v,125,120);V=y+4.25*N(v,49,37)
        for amp,params in self.ridges:z+=m*amp*gauss(U,V,*params)
        shade=np.zeros(len(v),dtype='f')
        Q=np.c_[x+1.84*N(v,26,45),y+2.3*N(v,36,44)]
        for controls,w,dep in self.creases:
            line=spline(controls,1.2)
            lo=line.min(0)-w*3.8;hi=line.max(0)+w*3.8
            ix=np.where((m>0)&(x>lo[0])&(x<hi[0])&(y>lo[1])&(y<hi[1]))[0]
            d,j=cKDTree(line).query(Q[ix])
            t=j/(len(line)-1)
            alpha=np.sin(np.pi*t)**.63
            q=d/(w*(.51+.49*alpha))
            f=alpha*np.exp(-q**1.56)*m[ix]
            z[ix]-=dep*(1.21*f-.21*alpha*np.exp(-.12*q**2)*m[ix])
            shade[ix]+=f
        dd=(N(v,28,6)*1.15+N(v,13,7)*.44+N(v,6.5,8)*.16)*warp
        if self.kind=='fat':
            dd+=2.4*N(v,54,110)+.61*N(v,21,100)+.29*N(v,11,24)
        v+=n*(dd*rel)[:,None]
        # Even out very small triangles and remove normal singularities
        adj=coo_matrix((np.ones(faces.size,'f'),(faces.ravel(),faces[:,[1,2,0]].ravel())),shape=(len(v),len(v))).tocsr()
        cnt=np.maximum(1,adj.sum(axis=1).A)
        for _ in range(4):v+=.46*(adj@v/cnt-v)
        col,curves=paint(self,v,n)
        col*=1-np.clip(shade[:,None],0,1)*np.array([.074,.147,.165])
        # one Y reflection transforms raster axes to a right handed Blender frame
        tri=v[faces[::50]]
        if np.sum(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])*n[faces[::50,0]])>0:faces=faces[:,::-1]
        if not np.isfinite(v).all():raise ValueError('non-finite coordinates')
        edges=faces[:,[0,1,1,2,2,0]].reshape(-1,2).astype('int64')
        forward=edges[:,0]*len(v)+edges[:,1];reverse=edges[:,1]*len(v)+edges[:,0]
        if not np.array_equal(np.sort(forward),np.sort(reverse)) or len(np.unique(forward))!=len(forward):
            raise ValueError('open surface')
        np.savez(target/(self.id+'.npz'),v=v,f=faces.copy(),col=col,kind=self.kind)
        (target/(self.id+'.json')).write_text(json.dumps(curves))
        msg(self.id,self.kind,len(v),'vertices',len(curves),'vessels',v.min(0).round(),v.max(0).round())

def trace(lines,seed):
    rng=np.random.default_rng(seed)
    out=[]
    def branch(path,width,order,blue,opacity):
        path=np.asarray(path,float)
        s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
        if s[-1]<8:return
        t=np.linspace(0,1,int(s[-1]/1.45)+2)
        p=CubicSpline(s/s[-1],path,bc_type='natural')(t)
        dp=np.gradient(p,axis=0)
        dp=dp/np.maximum(1e-5,np.linalg.norm(dp,axis=1,keepdims=True))
        wig=np.zeros(len(t))
        for L,amp in [(34,.045),(12,.041),(4,.046)]:
            m=int(s[-1]/L)+2
            wig+=CubicSpline(np.linspace(0,1,m),rng.normal(size=m))(t)*min(L,s[-1]*.16)*amp
        p+=np.stack((-dp[:,1],dp[:,0]),1)*wig[:,None]*np.minimum(1,t[:,None]*8)
        r=width*(1-.89*t**1.5)*(.93+.07*np.sin(21*t+seed))
        out.append((p,r,blue,opacity))
        if order==0:return
        count=min(6,int(s[-1]/58)+1)
        side=rng.choice([-1,1])
        for i in range(count):
            j=int(len(t)*(.1+.72*(i+rng.uniform(.1,.9))/count))
            angle=np.arctan2(dp[j,1],dp[j,0])+rng.uniform(.43,1.26)*side
            side*=-1
            l=rng.uniform(.18,.42)*min(285,s[-1])
            v=p[j].copy();q=[v.copy()]
            for _ in range(4):
                angle+=rng.normal(0,.29)
                v+=l*.25*np.array([cos(angle),sin(angle)])
                q.append(v.copy())
            branch(q,r[j]*rng.uniform(.52,.8),order-1,blue,opacity*.81)
    for args in lines:branch(*args)
    return out
pal={'fat':([222,119,48],[184,70,35]),'bowel':([224,142,130],[163,72,74]),'fascia':([212,132,124],[154,59,62]),'bed':([158,63,45],[94,27,32]),'roof':([211,110,71],[171,62,44]),'fold':([211,125,111],[151,62,64]),'strand':([239,171,142],[196,104,89])}
def paint(o,v,n):
    kind=o.kind
    seed=int(o.id)+18
    x,y,z=v.T
    a,b=map(lambda c:np.array(c,dtype='f'),pal[kind])
    if o.tint is not None:
        delta=(np.array(o.tint)-a)*.8
        a+=delta;b+=delta*.82
    broad=N(v,71,seed);mid=N(v,27,seed+10); fine=N(v,10,seed+20);grain=N(v,4.3,seed+12)
    mottled=broad*.63+mid*.35+fine*.17+grain*.1
    col=a+(b-a)*clip(.28+.20*mottled+.12*N(v,150,17))[:,None]
    if kind=='fat':
        col+=np.array([5,10,6])*np.tanh(1.23*N(v,33,27)+.35*fine)[:,None]
        col+=np.array([1,4,7])*clip((fine+.55*grain-.28))[:,None]
    if kind in ('fascia','roof','fold','bowel'):
        col+=np.array([-26,-12,6])*clip(.65*mid+.25*fine-.48)[:,None]
    if kind in ('fascia','roof','fold'):
        theta={'fascia':-.63,'roof':.47,'fold':.52}[kind]
        u=x*cos(theta)+y*sin(theta);w=y*cos(theta)-x*sin(theta)
        fibres=N(np.stack([u,w+3.5*broad+1.3*mid,z],1),[96,5.5,46],16)
        col+=np.array([3,4,3])*fibres[:,None]
    tint=clip(.5+n[:,2]*1.3)
    for color,params in o.marks:
        weight,xc,yc,r,h,*rot=params
        f=clip(gauss(x+5*mid+2.5*fine,y+5*broad+3*fine,xc,yc,r,h,*rot)*weight*(1+.14*mid+.08*fine+.045*grain))*tint
        col+=(np.array(color)-col)*f[:,None]
    col+=np.array([2.7,2.0,2.0])*(grain+.65*fine)[:,None]
    curves=trace(o.lines,seed)
    data=[]
    for blue in [False,True]:
        segs=[]
        for p,r,is_blue,opacity in curves:
            if blue!=is_blue:continue
            segs.append(np.c_[p,r,np.full(len(p),opacity)])
            if max(r)>=.6:data.append([int(blue),opacity,np.c_[p,r].round(3).tolist()])
        if not segs:continue
        pts=np.concatenate(segs)
        d,i=cKDTree(pts[:,:2]).query(v[:,:2],distance_upper_bound=18,workers=5)
        j=np.where((i<len(pts))&(n[:,2]>.045))[0];ids=i[j]
        rr=pts[ids,2]; dist=d[j]
        f=(.26*np.exp(-(dist/(rr*2.8+1.9))**2)+.37*np.exp(-(dist/(rr*1.13+.84))**2))*pts[ids,3]*clip(rr*1.44)*clip(n[j,2]*4)
        col[j]+=(np.array([96,56,79] if blue else [133,23,30])-col[j])*f[:,None]
    col*=np.array([.992,.98,.99])
    if kind=='bed':col*=np.array([.88,.78,.78])
    if kind=='fat':col+=np.array([.5,4,2])
    return np.clip(col/255,.025,1).astype('f'),data


def build():
    plan=json.loads((root/'plan.json').read_text(encoding='utf-8'))
    for index,part in enumerate(plan['parts'],1):
        body=Body(f'{index:02}',part['kind'],part['bounds'],part['step'])
        body.tint=part.get('color')
        operations={'el':body.el,'tube':body.tube,'stain':body.stain,'vessel':body.vessel,'crease':body.crease,'ridge':body.ridge}
        for op,*args in part['ops']:
            if not config['vessels'] and op=='vessel': continue
            operations[op](*args)
        body.finish(part['warp'])
    from viewer_mesh import finish
    finish(target,root,config)

if __name__=='__main__':build()
