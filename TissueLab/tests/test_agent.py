"""Local-only tests. No actual OpenAI sign-in, billable inference, or patient data."""
from pathlib import Path
import base64, secrets, sys, time, io, uuid, pytest, json, threading, os, hashlib
from urllib.parse import urlsplit,parse_qs
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from cryptography.hazmat.primitives.asymmetric import rsa
import jwt, cv2, numpy as np
from PIL import Image
import connection as c, server, pipeline, plan
from connection import Problem
URL='http://127.0.0.1:8743'
HEADERS={'Origin':URL,'X-TissueLab':'1'}
def get(client,route):return client.get(route,base_url=URL)
def post(client,route,data):return client.post(route,base_url=URL,headers=HEADERS,json=data)
def upload(client,data):return client.post('/api/input',base_url=URL,headers=HEADERS,data={'media':data})
def values(q): return {k:v[0] for k,v in parse_qs(urlsplit(q).query).items()}
def picture():
    f=io.BytesIO()
    Image.new('RGB',(640,360),(213,78,45)).save(f,'PNG')
    f.seek(0);return (f,'im.png')
@pytest.fixture
def app(tmp_path):return server.make_app(tmp_path)
def session_setup(app,client,monkeypatch,no_plan=False):
    signer=rsa.generate_private_key(public_exponent=65537,key_size=2048)
    public=json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(signer.public_key()))
    public.update(kid='fixture',use='sig',alg='RS256')
    cid='oaiapp_'+uuid.uuid4().hex
    auth=values(post(client,'/api/auth',{}).json['url'])
    assert auth['client_id']=='dynamic_agent_client' and auth['redirect_uri']==URL+'/auth/callback'
    assert auth['agent_name_hint']=='TissueLab' and auth['ext_agent_host_id'].startswith('urn:uuid:')
    assert auth['code_challenge_method']=='S256'
    assert c.USE in auth['scope'].split()
    payload={'iss':c.ISSUER,'aud':cid,'sub':'tester','nonce':auth['nonce'],'iat':int(time.time()),'exp':int(time.time())+3600,'name':'Studio'}
    id_token=jwt.encode(payload,signer,algorithm='RS256',headers={'kid':'fixture'})
    class Fixture:
        def __init__(self,r):self.r=r;self.status_code=200
        def json(self):return self.r
        def raise_for_status(self):pass
    def fakeget(url,**kw):
        if url==c.ISSUER+'/.well-known/openid-configuration':return Fixture(dict(issuer=c.ISSUER,jwks_uri=c.ISSUER+'/jwks',revocation_endpoint=c.ISSUER+'/revoke'))
        if url==c.ISSUER+'/jwks':return Fixture(dict(keys=[public]))
        if url==c.API+'/models':
            assert kw['headers']['Authorization']=='Bearer fixture-token'
            return Fixture(dict(models=[dict(slug='vision-fixture',visibility='list',input_modalities=['image'])]))
        raise AssertionError
    def fakepost(url,**kw):
        if url==c.ISSUER+'/revoke':
            assert kw['data']['token']=='renew'
            return Fixture({})
        assert url==c.TOKEN
        d=kw['data']
        assert d['resource']==c.API and d['client_id']==cid and 'client_secret' not in d
        if d['grant_type']=='authorization_code':
            assert d['redirect_uri']==auth['redirect_uri']
            assert base64.urlsafe_b64encode(hashlib.sha256(d['code_verifier'].encode()).digest()).decode().rstrip('=')==auth['code_challenge']
        else:assert d['refresh_token']=='renew' and 'scope' not in d
        return Fixture(dict(access_token='fixture-token',id_token=id_token,scope='openid' if no_plan else c.SCOPE,expires_in=3600,refresh_token='renew'))
    monkeypatch.setattr(c.requests,'get',fakeget);monkeypatch.setattr(c.requests,'post',fakepost)
    path='/auth/callback?code=local-placeholder&client_id='+cid+'&state='
    get(client,path+'bad')
    assert not get(client,'/api/status').json['signed']
    assert get(client,path+auth['state']).status_code==303
    s=get(client,'/api/status').json
    assert s['signed'] and s['plan']==(not no_plan)
    assert 'fixture-token' not in repr(s)
    with pytest.raises(Problem):c.verify_id(id_token,cid,'wrong')
    with pytest.raises(jwt.InvalidAudienceError):c.verify_id(id_token,cid+'b',auth['nonce'])
    return s

def test_auth(app,monkeypatch,tmp_path):
    x=app.test_client()
    s=session_setup(app,x,monkeypatch)
    assert get(x,'/api/models').json['models'][0]['id']=='vision-fixture'
    p=next(iter(app.agent.sessions.values()));p['expires']=0
    assert get(x,'/api/models').status_code==200 and p['expires']>time.time()
    assert not get(app.test_client(),'/api/status').json['signed']
    assert post(x,'/api/logout',{}).json['revoked']
    new=values(post(x,'/api/auth',dict(profile=s['profile'])).json['url'])
    assert 'agent_name_hint' not in new and new['client_id']==p['client']
    store=(tmp_path/'installation.json').read_text()
    assert 'renew' not in store and 'fixture-token' not in store and 'id_token' not in store

def test_reject(app,monkeypatch):
    x=app.test_client()
    session_setup(app,x,monkeypatch,True)
    assert post(x,'/api/jobs',dict(width=128,quality='fast')).status_code==400
    assert x.post('/api/auth',json={},base_url=URL).status_code==403
    assert x.get('/',base_url='http://other').status_code==403
    assert upload(x,(io.BytesIO(b'bad data'),'frame.mp4')).status_code==400

def test_sse():
    data=['data: {"type":"response.output_text.delta","delta":"ok"}','data: {"type":"response.completed","response":{"status":"completed"}}']
    assert c.parse_events(data,threading.Event())=='ok'
    for stream in [data[:1],['data: {"type":"response.failed"}'],['data: [DONE]']]:
        with pytest.raises(Problem):c.parse_events(stream,threading.Event())
    for raw in ['{"parts":[]}', '{"parts":[{"name":"a","kind":"roof","ops":[["exec","x"]]}]}','{"error":"no"}','{"parts":[{"kind":"fat","ops":[["el", 1,1,NaN,20,20,20,0,8]]}]}']:
        with pytest.raises(Problem):plan.parse(raw)

def test_frames_and_privacy(app,tmp_path):
    x=app.test_client()
    r=upload(x,[picture(),picture()]).json
    assert len(r['frames'])==2
    url='/api/input/'+r['tag']
    assert get(app.test_client(),url+'/0').status_code==404
    assert get(x,url+'/0').content_type=='image/jpeg'
    assert post(x,url+'/clear',{}).status_code==200
    assert not (tmp_path/'inputs'/r['tag']).exists()
    path=tmp_path/'fixture.avi'
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),10,(320,240))
    for i in range(36):
        frame=np.full((240,320,3),40,np.uint8)
        cv2.circle(frame,(40+i*6,100),32,(55,66,194),-1);writer.write(frame)
    writer.release()
    r=upload(x,(io.BytesIO(path.read_bytes()),path.name)).json
    assert len(r['frames'])==8 and len(list((tmp_path/'inputs'/r['tag']).glob('*.jpg')))==8

@pytest.mark.skipif(not os.getenv('BLENDER_TEST'),reason='Set BLENDER_TEST=1 for Blender integration')
def test_real_blender(app,monkeypatch,tmp_path):
    x=app.test_client()
    session_setup(app,x,monkeypatch)
    get(x,'/api/models')
    r=upload(x,[picture(),picture()]).json
    plan_data={'summary':'合成测试','parts':[dict(name='左侧脂肪',kind='fat',color=[215,108,44],ops=[
        ['el',226,304,-35,441,415,160,21,30],['el',275,272,75,197,181,95,-21,33],['crease',[[30,340],[131,300],[281,258]],12,19],
        ['ridge',-9,196,197,126,16,25],['stain',[125,56,79],.6,260,281,54,34,0]]),
        dict(name='弯曲肠袢',kind='bowel',ops=[['tube',[[345,900,96,131,113],[501,645,150,148,127],[771,514,154,132,131],[1068,610,136,129,131],[1310,806,138,129,111]],26],['vessel',[[402,801],[459,694],[633,599],[755,577]],2.5,2,False,.8]])]}
    calls=[]
    def fakequery(url,**kw):
        assert url==c.API+'/responses'
        args=kw['json'];assert args['stream'] and args['store']==False and args['model']=='vision-fixture'
        imgs=[a for a in args['input'][0]['content'] if a['type']=='input_image']
        assert len(imgs)==len(calls)+1 and Image.open(io.BytesIO(base64.b64decode(imgs[0]['image_url'].split(',')[1]))).size==(640,324)
        calls.append(url)
        class Response:
            status_code=200
            def __enter__(self):return self
            def __exit__(self,*exc):pass
            def iter_lines(self):
                yield 'data: '+json.dumps(dict(type='response.output_text.delta',delta=json.dumps(plan_data)))
                yield 'data: '+json.dumps(dict(type='response.completed',response={'status':'completed'}))
        return Response()
    monkeypatch.setattr(c.requests,'post',fakequery)
    data=dict(model='vision-fixture',tag=r['tag'],order=[1],quality='fast',width=97,review=True,vessels=True,crop=10)
    assert post(x,'/api/jobs',data).status_code==400
    data['consent']=True
    j=post(x,'/api/jobs',data).json['tag']
    assert get(app.test_client(),'/api/jobs/'+j).status_code==404
    for _ in range(180):
        r=get(x,'/api/jobs/'+j).json
        if r['state']!='running':break
        time.sleep(1)
    print(r)
    assert r['state']=='done' and r['metrics']['objects']==3 and len(calls)==2
    assert get(x,'/api/jobs/'+j+'/TissueLab.blend').status_code==200
    assert get(x,'/api/jobs/'+j+'/engine.log').status_code==404
    assert (tmp_path/'asset'/j/'preview.bin').stat().st_size>100
    from test_mujoco_export import check_export
    check_export(app,x,j,app.assets/j/r['filename'],r['metrics'])


def test_cancel_and_resubmit(app,monkeypatch):
    started=threading.Event()
    def holding(self,plan,config,trial=False):
        started.set()
        self.stop.wait(6)
        self.check()
    monkeypatch.setattr(pipeline.Job,'mesh',holding)
    monkeypatch.setattr(pipeline,'BLENDER','offline test')
    client=app.test_client()
    data=dict(demo=True,quality='normal',width=128,vessels=False)
    assert get(client,'/health').json['app']=='TissueLab'
    for _ in range(2):
        started.clear()
        tag=post(client,'/api/jobs',data).json['tag']
        assert started.wait(3)
        assert post(client,'/api/jobs',data).status_code==400
        assert post(app.test_client(),'/api/jobs/'+tag+'/cancel',{}).status_code==404
        assert post(client,'/api/jobs/'+tag+'/cancel',{}).status_code==200
        for n in range(120):
            state=get(client,'/api/jobs/'+tag).json['state']
            if state=='cancelled':break
            time.sleep(.02)
        assert state=='cancelled'
        assert get(client,'/api/jobs/'+tag+'/TissueLab.blend').status_code==404

def test_network_check_no_credentials(app,monkeypatch):
    seen=[]
    class Probe:
        def __init__(self,auth):self.status_code=200 if auth else 401
        def json(self):
            if self.status_code==401:return {'error':{'type':'unauthorized'}}
            return dict(issuer=c.ISSUER,jwks_uri=c.ISSUER+'/keys',
                token_endpoint=c.TOKEN,authorization_endpoint=c.ISSUER+'/api/accounts/authorize')
        def raise_for_status(self):pass
    def mockget(url,**kw):
        assert 'headers' not in kw and 'data' not in kw
        seen.append(url)
        return Probe(url.startswith(c.ISSUER))
    monkeypatch.setattr(c.requests,'get',mockget)
    assert post(app.test_client(),'/api/services',{}).json==dict(identity=True,models=True)
    assert seen==[c.ISSUER+'/.well-known/openid-configuration',c.API+'/models']

def test_rejected_refresh(app,monkeypatch):
    x=app.test_client()
    s=session_setup(app,x,monkeypatch)
    p=next(iter(app.agent.sessions.values()));p['expires']=0
    class Rejection:
        status_code=400
        def json(self):return {'error':'invalid_grant'}
    monkeypatch.setattr(c.requests,'post',lambda *a,**k: Rejection())
    assert get(x,'/api/models').status_code==400
    assert not get(x,'/api/status').json['plan']
    assert not p['refresh'] and not p['token']
    auth=values(post(x,'/api/auth',dict(profile=s['profile'])).json['url'])
    assert auth['client_id']==p['client'] and auth['prompt']=='consent'

def test_static_and_sample(app):
    x=app.test_client()
    for url in ['/','/static/logo.svg','/static/app.js','/static/viewer.js','/static/style.css','/static/preview.bin','/static/front.png','/static/clay.png','/static/side.png']:
        response=get(x,url)
        assert response.status_code==200 and len(response.data)>100
        response.close()
    assert len(json.loads((plan.BASE/'sample.json').read_text('utf-8'))['parts'])==10

