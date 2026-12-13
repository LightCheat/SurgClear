"""Numerical surface program interpreter. AST is data, never Python bytecode."""
import ast, math, operator, re, time, json, sys
from pathlib import Path
from functools import lru_cache
from math import pi, tau
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.interpolate import CubicSpline

F={k:getattr(math,k) for k in ('sin','cos','tan','atan2','tanh','sqrt','exp','log','hypot','atan','asin','acos')}
def power(x,y):
    if abs(y)>32:raise ValueError('exponent outside +/-32')
    return math.pow(x,y)
F.update(min=min,max=max,abs=abs,pow=power,clamp=lambda x,a,b:min(b,max(a,x)),g=lambda x,c,w:math.exp(-((x-c)/w)**2))
OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv,ast.Pow:power,ast.Mod:operator.mod,
    ast.Gt:operator.gt,ast.GtE:operator.ge,ast.Lt:operator.lt,ast.LtE:operator.le,ast.Eq:operator.eq,ast.NotEq:operator.ne}
KINDS={'fat','bowel','fold','fascia','bed','roof','strand'}
def need(condition,text):
    if not condition:raise ValueError(text)
def scalar(x):
    need(type(x) in (float,int,bool) and abs(x)<=1e12 and math.isfinite(x),'finite real number required')
    return float(x)
class Drawing:
    def __init__(self,code):
        need(len(code)<=90000,'code too long')
        self.values={'pi':pi,'tau':tau}
        self.steps=0;self.functions={};self.parts={};self.lines=[]
        self.start=time.monotonic()
        tree=ast.parse(code)
        need(sum(1 for _ in ast.walk(tree))<20000,'program too large')
        allowed=(ast.Module,ast.FunctionDef,ast.arguments,ast.arg,ast.Assign,ast.Name,ast.Load,ast.Store,ast.Constant,ast.If,
                 ast.Return,ast.Expr,ast.Call,ast.List,ast.Tuple,ast.BinOp,ast.UnaryOp,ast.UAdd,ast.USub,ast.IfExp,ast.Compare,*OPS)
        for n in ast.walk(tree):
            need(isinstance(n,allowed),'unsupported '+type(n).__name__)
            if isinstance(n,ast.Call):need(isinstance(n.func,ast.Name) and not n.keywords,'simple calls only')
            if isinstance(n,ast.Name):need(not n.id.startswith('_'),'private name')
        for n in tree.body:
            if isinstance(n,ast.FunctionDef):
                a=n.args
                need(not(n.decorator_list or a.defaults or a.kwonlyargs or a.vararg or a.kwarg or a.posonlyargs or n.returns or any(x.annotation for x in a.args)),'use plain function signatures')
                need(n.name not in self.functions and not n.name.startswith('_') and n.name not in F,'bad function name')
                self.functions[n.name]=([x.arg for x in a.args],n.body)
            elif isinstance(n,ast.Assign):
                self.assign(n,self.values,0)
            elif isinstance(n,ast.Expr) and isinstance(n.value,ast.Call):
                fn=n.value.func.id;args=n.value.args
                if fn=='surface':
                    need(len(args)==7,'surface expects 7 arguments')
                    name,kind,color,top=[ast.literal_eval(x) for x in args[:4]]
                    need(isinstance(name,str) and 1<=len(name)<=40 and name not in self.parts and '\x00' not in name,'distinct short names')
                    need(kind in KINDS and top in ('sheet','loft','ring'),'unknown material or topology')
                    need(isinstance(color,(tuple,list)) and len(color)==3,'RGB required')
                    need(isinstance(args[4],ast.Name) and args[4].id in self.functions,'missing surface function')
                    nu,nv=[int(self.calc(q,self.values,0)) for q in args[5:]]
                    self.parts[name]=(kind,[scalar(x) for x in color],top,args[4].id,max(8,min(nu,76)),max(8,min(nv,76)))
                elif fn=='vessel':
                    name,points,width,blue=[ast.literal_eval(q) for q in args]
                    need(2<=len(points)<=24 and len(self.lines)<100,'vessel point count')
                    self.lines.append((name,[[scalar(x),scalar(y)] for x,y in points],min(4,max(.35,scalar(width))),int(bool(blue))))
                else:raise ValueError('only surface or vessel is allowed at top level')
            else:raise ValueError('invalid top-level statement')
        need(2<=len(self.parts)<=18,'two to eighteen surfaces required')
        need(all(name in self.parts for name,*_ in self.lines),'unknown vessel parent')
    def assign(self,n,env,depth):
        need(len(n.targets)==1 and isinstance(n.targets[0],ast.Name),'assign one name')
        env[n.targets[0].id]=scalar(self.calc(n.value,env,depth))
    def calc(self,n,env,d):
        self.steps+=1
        if self.steps%4096==0:need(self.steps<=14000000 and time.monotonic()-self.start<110,'computation limit reached')
        if isinstance(n,ast.Constant):return scalar(n.value)
        if isinstance(n,ast.Name):return env[n.id] if n.id in env else self.values[n.id]
        if isinstance(n,ast.BinOp):return scalar(OPS[type(n.op)](self.calc(n.left,env,d),self.calc(n.right,env,d)))
        if isinstance(n,ast.UnaryOp):return (-1 if isinstance(n.op,ast.USub) else 1)*self.calc(n.operand,env,d)
        if isinstance(n,ast.IfExp):return self.calc(n.body if self.calc(n.test,env,d) else n.orelse,env,d)
        if isinstance(n,ast.Compare):
            need(len(n.ops)==1,'split chained comparisons')
            return OPS[type(n.ops[0])](self.calc(n.left,env,d),self.calc(n.comparators[0],env,d))
        if isinstance(n,ast.Call):
            args=[self.calc(a,env,d) for a in n.args]
            name=n.func.id
            return scalar(F[name](*args) if name in F else self.call(name,args,d+1))
        raise ValueError('expected numeric expression')
    def call(self,name,args,d=0):
        need(d<14,'no recursion')
        names,body=self.functions[name]
        need(len(args)==len(names),'wrong argument count')
        env=dict(zip(names,args))
        def run(items):
            for n in items:
                if isinstance(n,ast.Assign):self.assign(n,env,d)
                elif isinstance(n,ast.If):
                    r=run(n.body if self.calc(n.test,env,d) else n.orelse)
                    if r is not None:return r
                elif isinstance(n,ast.Return):
                    if isinstance(n.value,(ast.List,ast.Tuple)):return [self.calc(q,env,d) for q in n.value.elts]
                    return self.calc(n.value,env,d)
                else:raise ValueError('invalid function statement')
        value=run(body)
        need(value is not None,'missing return')
        return value
    def vessels(self,name):
        for parent,points,width,blue in self.lines:
            if parent!=name:continue
            a=np.asarray(points,float)
            s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(a,axis=0),axis=1))]
            if np.any(np.diff(s)<1) or s[-1]>4500 or np.abs(a).max()>3000:continue
            t=np.linspace(0,1,int(s[-1]/1.3)+2)
            xy=CubicSpline(s,a,bc_type='natural')(s[-1]*t)
            yield [blue,.86,np.c_[xy,width*(1-.87*t**1.5)].round(3).tolist()]
    def mesh(self,name,pitch):
        kind,rgb,top,fn,nu,nv=self.parts[name]
        cyclic=[top=='ring',top!='sheet']
        A=np.linspace(0,1,nu,endpoint=not cyclic[0]);B=np.linspace(0,1,nv,endpoint=not cyclic[1])
        grid=np.asarray([[self.call(fn,(float(u),float(v))) for v in B] for u in A],float)
        dim=4 if top=='sheet' else 3
        need(grid.ndim==3 and grid.shape[2] in (dim,dim+3) and np.max(np.abs(grid))<3500,'check return dimensions and coordinates')
        if dim==4:need(np.min(grid[:,:,2]-grid[:,:,3])>=2,'sheet front must be higher than back')
        samples=[]
        for ax,n in enumerate((nu,nv)):
            length=np.linalg.norm(np.diff(grid[:,:,:3],axis=ax),axis=-1).sum(axis=ax).max()
            cnt=int(np.clip(length/pitch,n,420))
            samples.append(np.linspace(0,n-int(not cyclic[ax]),cnt,endpoint=not cyclic[ax]))
        U,V=np.meshgrid(*samples,indexing='ij')
        for ax,wrap in enumerate(cyclic):
            grid=np.pad(grid,[(3,3) if i==ax else (0,0) for i in range(3)],mode='wrap' if wrap else 'edge')
        G=np.stack([map_coordinates(grid[:,:,i],[U+3,V+3],order=3) for i in range(grid.shape[2])],axis=-1)
        if dim==4:G[:,:,3]=np.minimum(G[:,:,3],G[:,:,2]-2)
        H,W=U.shape
        matrix=np.arange(H*W).reshape(H,W)
        def cells(a):
            b=np.roll(a,-1,axis=0);c=np.roll(b,-1,axis=1);d=np.roll(a,-1,axis=1)
            return np.stack([a,b,c,a,c,d],-1)[:H-int(not cyclic[0]),:W-int(not cyclic[1])].reshape(-1,3)
        f=cells(matrix)
        v=G[:,:,:3].reshape(-1,3)
        col=G[:,:,dim:].reshape(-1,3) if G.shape[2]>dim else np.tile(rgb,(len(v),1))
        if top=='sheet':
            N=len(v)
            boundary=np.r_[matrix[:-1,0],matrix[-1,:-1],matrix[:0:-1,-1],matrix[0,:0:-1]]
            b=np.roll(boundary,-1);a=boundary
            sides=np.stack([b,a,a+N,b,a+N,b+N],axis=-1).reshape(-1,3)
            f=np.vstack([f,f[:,::-1]+N,sides])
            v=np.vstack([v,G[:,:,[0,1,3]].reshape(-1,3)])
            col=np.vstack([col,col*.84])
        elif top=='loft':
            for idx in (matrix[0],matrix[-1,::-1]):
                center=len(v)
                f=np.vstack([f,np.column_stack([idx,np.roll(idx,-1),np.full(W,center)])])
                v=np.vstack([v,v[idx].mean(0)])
                col=np.vstack([col,col[idx].mean(0)])
        tri=v[f]
        normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        need(np.min(np.linalg.norm(normal,axis=1))>1e-6,'collapsed faces, avoid zero-radius endpoints')
        volume=np.sum(tri[:,0]*normal)/6
        need(abs(volume)>100 and v[:,2].min()>-1200 and v[:,2].max()<720,'bad depth or enclosed volume')
        if volume>0:f=f[:,::-1]
        x,y,z=v.T
        noise=5*np.sin(.052*x+.033*y)*np.cos(.055*z+.029*y)+2*np.sin(.23*x-.135*y+.04*z)
        col=np.clip((col+noise[:,None]*np.array([.6,1,.74]))/255,.025,1)
        return v.astype('f'),f.astype('i'),col.astype('f'),kind
def main(root):
    data=json.loads((root/'config.json').read_text('utf8'))
    model=Drawing((root/'geometry.txt').read_text('utf8'))
    dest=root/'shapes';dest.mkdir(exist_ok=True)
    parts=[]
    for i,name in enumerate(model.parts,1):
        v,f,col,kind=model.mesh(name,data['pitch'])
        np.savez(dest/f'{i:02}.npz',v=v,f=f,col=col,kind=kind)
        (dest/f'{i:02}.json').write_text(json.dumps(list(model.vessels(name)) if data['vessels'] else []))
        parts.append(dict(name=name,kind=kind))
    (root/'plan.json').write_text(json.dumps(dict(parts=parts,summary='直接建模 · 由本次图像生成独立曲面程序。完整造型代码见geometry.txt。'),ensure_ascii=False),encoding='utf8')
    from viewer_mesh import finish
    finish(dest,root,data)
if __name__=='__main__':
    root=Path(sys.argv[1])
    try:main(root)
    except Exception as e:
        (root/'diagnostic.txt').write_text(type(e).__name__+' '+str(e).splitlines()[0][:140],encoding='utf8')
        raise

