import json, math, re
from connection import Problem
from pathlib import Path

BASE=Path(__file__).resolve().parent
KINDS={'fat','bowel','fold','fascia','bed','roof','strand'}
def require(ok):
    if not ok:raise ValueError('schema')

def num(v,lo,hi):
    require(type(v) in (int,float) and math.isfinite(v))
    return max(lo,min(hi,v))

def vec(v,bounds):
    require(type(v)==list and len(v)==len(bounds))
    return [num(x,*r) for x,r in zip(v,bounds)]

def color(c):return vec(c,[(0,255)]*3)
XY=[(-150,1430),(-150,1110)]
XYZ=XY+[(-365,240)]
def path(points,tube=False):
    require(type(points)==list and 2<=len(points)<=16)
    out=[]
    for point in points:
        p=vec(point,XYZ+[(15,210),(15,210)] if tube else XY)
        if not out or math.dist(out[-1][:2],p[:2])>=6:out.append(p)
    require(len(out)>=2 and sum(math.dist(x[:2],y[:2]) for x,y in zip(out,out[1:]))<3850)
    return out

def part(a):
    require(a['kind'] in KINDS and type(a['ops'])==list and 1<=len(a['ops'])<=110)
    title=re.sub(r'[^\w\u4e00-\u9fff ·-]','',str(a['name']))[:16] or '局部组织'
    ops=[];boxes=[];tubes=0
    for op,*v in a['ops']:
        if op=='el':
            if len(v)==6:v+=[0]
            if len(v)==7:v+=[26]
            x,y,z,r,s,t,theta,k=vec(v,XYZ+[(14,760),(14,615),(14,220),(-360,360),(1,72)])
            ca,sa=math.cos(math.radians(theta)),math.sin(math.radians(theta))
            u=math.hypot(r*ca,s*sa)+k;w=math.hypot(r*sa,s*ca)+k
            boxes.append([x-u,x+u,y-w,y+w,z-t-k,z+t+k])
            ops.append([op,x,y,z,r,s,t,theta,k])
        elif op=='tube':
            tubes+=1
            require(tubes<=3)
            pts=path(v[0],True)
            for x,y,z,r,h in pts:boxes.append([x-r-50,x+r+50,y-r-50,y+r+50,z-h-50,z+h+50])
            ops.append([op,pts,num(v[1] if len(v)>1 else 24,4,62),False,24])
        elif op=='crease':
            w=num(v[1],8,42)
            ops.append([op,path(v[0]),w,num(v[2],1,min(32,w*1.48))])
        elif op=='ridge':
            ops.append([op,*vec(v,[(-16,16)]+XY+[(12,400),(7,250),(-360,360)])])
        elif op=='stain':
            ops.append([op,color(v[0]),*vec(v[1:],[(.01,1.25)]+XY+[(4,450),(4,350),(-360,360)])])
        elif op=='vessel':
            require(type(v[3])==bool)
            ops.append([op,path(v[0]),num(v[1],.35,4),int(num(v[2],0,2)),v[3],num(v[4],.1,1)])
        else:raise ValueError('unknown op')
    require(boxes)
    bounds=[(min(col)-39 if i%2==0 else max(col)+39) for i,col in enumerate(zip(*boxes))]
    require(bounds[0]<1280 and bounds[1]>0 and bounds[2]<960 and bounds[3]>0)
    return dict(name=title,kind=a['kind'],ops=ops,step=1,bounds=bounds,warp=.81,color=color(a['color']) if a.get('color') else None)

def parse(raw):
    try:
        require(len(raw)<120000)
        doc=json.loads(re.sub(r'^```(?:json)?\s*|\s*```$','',raw.strip()))
        if doc.get('error'):raise Problem('未辨认出可建模的人体组织。请更换主视角或清晰度更高的素材。')
        items=doc['parts']
        require(1<=len(items)<=11 and sum(len(i['ops']) for i in items)<=360)
        require(sum(op[0]=='tube' for item in items for op in item['ops'])<=14)
        require(sum(op[0]=='vessel' for item in items for op in item['ops'])<=70)
        parts=[part(a) for a in items]
        require(sum(op[0] in ('tube','el') for item in parts for op in item['ops'])>=2)
        bed=json.loads((BASE/'sample.json').read_text('utf8'))['parts'][0]
        bed.update(name='深部衬底',ops=[['el',640,480,-350,1150,912,109,0,44]])
        return dict(summary=str(doc.get('summary','局部组织造型，背面按轮廓推断。'))[:360],parts=[bed,*parts])
    except (KeyError,ValueError,TypeError,IndexError,AttributeError,OverflowError,RecursionError) as e:
        raise Problem('模型返回的结构参数不完整或超出限制，已停止。可以减少视角或简化要求再试。') from e

