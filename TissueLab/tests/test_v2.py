from test_agent import app, get, post, upload, picture, session_setup, HEADERS, URL
import pytest, math, json, io, os, re, time, threading, pathlib
import cv2, numpy as np
import server, pipeline, connection as c
from plan import BASE
from meter import aggregate,options,counts,rate_snapshot
from history import clean_name,reserve
from freeform import Drawing
from PIL import Image

def program():
    return (BASE/'direct_prompt.txt').read_text('utf8').split('语法示例\n')[1].split('必须根据')[0]

def test_efforts_and_meters():
    m=options(dict(slug='a',supported_reasoning_levels=[{'effort':'low'},'xhigh',{'reasoningEffort':'medium'},'low'],default_reasoning_level='medium'))
    assert m['efforts']==['low','xhigh','medium'] and m['default']=='medium'
    assert options(dict(slug='b'))['efforts']==[]
    u=counts(dict(input_tokens=100,output_tokens=50,output_tokens_details={'reasoning_tokens':35},input_tokens_details={'cached_tokens':40}))
    assert aggregate([u,u])['total']==300 and aggregate([u,u])['reasoning']==70
    assert aggregate([counts(None),u])['total'] is None
    assert aggregate([counts(None),u])['reported']==150
    assert aggregate([],True)['total']==0
    assert rate_snapshot({}) is None
    r=rate_snapshot({'X-RateLimit-Remaining-Tokens':'771','X-RateLimit-Reset-Tokens':'1m10s'})
    assert r['remaining']==771 and 69<=r['expires']-time.time()<=71

def test_freeform():
    d=Drawing(program())
    for name in d.parts:
        v,f,col,kind=d.mesh(name,7)
        assert v.shape==col.shape and len(v)>100
        e=f[:,[0,1,1,2,2,0]].reshape(-1,2).astype(np.int64)
        assert np.array_equal(np.sort(e[:,0]*len(v)+e[:,1]),np.sort(e[:,1]*len(v)+e[:,0]))
        assert len(np.unique(e[:,0]*len(v)+e[:,1]))==len(e)
    for code in ('import sys','open("file")','def f(x):\n    return x.real','while True: pass','x=2**999'):
        with pytest.raises((ValueError,SyntaxError)):Drawing(code+'\n'+program())

def test_same_second(tmp_path):
    t='20261201_070209'
    assert reserve(tmp_path,t).name==t
    assert reserve(tmp_path,t).name==t+'_02'
    assert clean_name('C:\\a\\b\\病灶-1.png')=='病灶-1.png'
    assert clean_name('CON.jpg').startswith('_')

def grant(client,app,monkeypatch):
    s=session_setup(app,client,monkeypatch)
    monkeypatch.setattr(app.agent,'models',lambda *a:[dict(id='vision',name='Vision',efforts=['low','high'],default='low')])
    assert get(client,'/api/models').json['models'][0]['efforts']==['low','high']
    return s

def wait(client,tag):
    for _ in range(400):
        s=get(client,'/api/jobs/'+tag).json
        if s['state']!='running':return s
        time.sleep(.4)
    raise AssertionError('timeout')

@pytest.mark.parametrize('levels,selection,expected',[
    (['medium','high','xhigh'],{},'high'),
    (['low','medium'],{},None),
    ([],{},None),
    (['low','high'],{'effort':'low'},'low'),
    (['low','high'],{'effort':''},None),
])
def test_default_effort(app,monkeypatch,levels,selection,expected):
    x=app.test_client()
    session_setup(app,x,monkeypatch)
    monkeypatch.setattr(app.agent,'models',lambda *a:[dict(id='vision',name='Vision',efforts=levels)])
    get(x,'/api/models')
    source=upload(x,[picture()]).json
    observed=[]
    def capture(*args,**kwargs):
        observed.append(kwargs['effort'])
        raise c.Problem('test stop')
    monkeypatch.setattr(pipeline,'BLENDER','test')
    monkeypatch.setattr(pipeline,'inquire',capture)
    data=dict(width=128,quality='fast',model='vision',tag=source['tag'],order=[0],consent=True,**selection)
    tag=post(x,'/api/jobs',data).json['tag']
    assert wait(x,tag)['state']=='error'
    assert observed==[expected]

def test_mixed_history_and_ownership(app,tmp_path,monkeypatch):
    x=app.test_client();who=grant(x,app,monkeypatch)
    avi=tmp_path/'clip.avi';w=cv2.VideoWriter(str(avi),cv2.VideoWriter_fourcc(*'MJPG'),8,(320,240))
    for k in range(12):w.write(np.full((240,320,3),k*8+70,np.uint8))
    w.release()
    video=avi.read_bytes()
    original=picture()[0].read()
    r=upload(x,[(io.BytesIO(original),'图像 A.png'),(io.BytesIO(video),'镜头2.avi')]).json
    assert len(r['frames'])==9 and not list(app.assets.iterdir())
    data=dict(quality='normal',width=111,model='vision',effort='medium',tag=r['tag'],order=[3],consent=True,mode='direct')
    assert post(x,'/api/jobs',data).status_code==400
    data.update(directConsent=True)
    assert post(x,'/api/jobs',data).status_code==400
    assert not list(app.assets.iterdir())
    data.update(effort='low')
    def reject(*args,**kwargs):raise c.Problem('test stop')
    monkeypatch.setattr(pipeline,'inquire',reject)
    monkeypatch.setattr(pipeline,'BLENDER','test')
    j=post(x,'/api/jobs',data).json['tag']
    assert wait(x,j)['state']=='error'
    folder=app.assets/j
    assert (folder/'images'/'图像 A.png').read_bytes()==original
    assert (folder/'videos'/'镜头2.avi').read_bytes()==video
    assert (folder/'images'/'frames'/'3.jpg').exists()
    rec=get(x,'/api/history').json['records'][0]
    assert rec['filename']=='镜头2_'+j+'.blend' and rec['canRestore'] and rec['settings']['effort']=='low'
    assert rec['usage']['total'] is None
    assert get(app.test_client(),'/api/history').json['records']==[]
    assert get(app.test_client(),'/api/jobs/'+j).status_code==404
    assert post(app.test_client(),'/api/history/'+j+'/restore',{}).status_code==404
    x2=server.make_app(tmp_path)
    same=x2.test_client()
    get(same,'/api/status')
    with same.session_transaction(base_url=URL) as store:key=store['sid']
    x2.agent.sessions[key]={'key':who['profile'],'label':'test','scope':[c.USE],'token':'mock','expires':time.time()+800}
    restored=post(same,'/api/history/'+j+'/restore',{}).json
    assert restored['settings']['order']==[3] and restored['frames'][3]['source']=='镜头2.avi'
    assert get(same,'/api/input/'+restored['tag']+'/3').status_code==200
    assert post(same,'/api/input/'+restored['tag']+'/clear',{}).status_code==200
    assert (folder/'videos'/'镜头2.avi').is_file()

@pytest.mark.skipif(not os.environ.get('BLENDER_TEST'),reason='Needs Blender')
def test_direct_with_repair(app,monkeypatch,tmp_path):
    x=app.test_client();grant(x,app,monkeypatch)
    r=upload(x,[picture(),(picture()[0],'主视图 腹腔.png')]).json
    data=dict(mode='direct',directConsent=True,quality='fast',width=121,vessels=True,fillGaps=True,
              model='vision',effort='high',tag=r['tag'],order=[1,0],consent=True)
    calls=[]
    def fake(url,**kw):
        q=kw['json']
        assert q['reasoning']=={'effort':'high'}
        assert q['stream'] and q['store']==False
        assert 'surface(' in q['instructions'] and '["el"' not in q['instructions']
        imgs=[a for a in q['input'][0]['content'] if a['type']=='input_image']
        assert len(imgs)==(3 if len(calls)==2 else 2)
        calls.append(len(imgs))
        class Res:
            status_code=200
            headers={'x-ratelimit-remaining-tokens':'9021','x-ratelimit-reset-tokens':'2m'}
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def iter_lines(self):
                yield 'data: '+json.dumps({'type':'response.output_text.delta','delta':'bad()' if len(calls)==1 else program()})
                yield 'data: '+json.dumps({'type':'response.completed','response':{'status':'completed','usage':{'input_tokens':251,'output_tokens':149,'total_tokens':400,'output_tokens_details':{'reasoning_tokens':64},'input_tokens_details':{'cached_tokens':16}}}})
        return Res()
    monkeypatch.setattr(c.requests,'post',fake)
    tag=post(x,'/api/jobs',data).json['tag']
    status=wait(x,tag)
    assert status['state']=='done',status
    assert status['metrics']['filled'] and status['metrics']['objects']==3
    assert status['usage']['total']==1200 and status['usage']['reasoning']==192 and status['usage']['cached']==48
    assert status['usage']['requests']==3 and calls==[2,2,3]
    assert get(x,'/api/limits?model=vision').json['rate']['remaining']==9021
    assert status['filename']=='主视图 腹腔_'+tag+'.blend'
    f=app.assets/tag/status['filename']
    assert f.stat().st_size>10000
    output=get(x,'/api/jobs/'+tag+'/'+status['filename'])
    assert output.data==f.read_bytes() and 'attachment;' in output.headers['Content-Disposition']
    assert get(x,'/api/jobs/'+tag+'/geometry.txt').data.decode().strip().splitlines()==program().strip().splitlines()
    assert get(x,'/api/jobs/'+tag+'/history.json').status_code==404
    from test_mujoco_export import check_export
    check_export(app,x,tag,f,status['metrics'])

