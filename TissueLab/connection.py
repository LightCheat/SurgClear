"""OpenAI SIWC public local client. Only the host and public registration IDs persist."""
import base64, hashlib, json, secrets, time, uuid, threading, re
from pathlib import Path
from urllib.parse import urlencode, urlsplit
import jwt, requests
from meter import options,rate_snapshot

ISSUER='https://auth.openai.com'
API='https://api.openai.com/v1'
TOKEN=ISSUER+'/api/accounts/oauth/token'
USE='chatgpt.tokens.use.direct'
DYNAMIC='dynamic_agent_client'
SCOPE='openid profile email offline_access resource.invoke '+USE

class Problem(Exception):
    pass

class EndedGrant(Problem):
    pass

def check_services():
    """Optional connectivity check. Neither probe includes a session or media."""
    available={'identity':False,'models':False}
    try:
        d=discovery()
        available['identity']=(d.get('token_endpoint')==TOKEN and
            d.get('authorization_endpoint')==ISSUER+'/api/accounts/authorize' and
            endpoint(d['jwks_uri']).startswith(ISSUER+'/'))
    except (Problem,ValueError,KeyError,requests.RequestException):
        pass
    try:
        r=requests.get(API+'/models',timeout=8,allow_redirects=False)
        available['models']=r.status_code in (401,200) and isinstance(r.json(),dict)
    except (ValueError,requests.RequestException):
        pass
    return available

def endpoint(url):
    if urlsplit(url).netloc!='auth.openai.com' or urlsplit(url).scheme!='https':
        raise Problem('OpenAI身份服务地址不符，请检查网络。')
    return url

def discovery():
    r=requests.get(ISSUER+'/.well-known/openid-configuration',timeout=12,allow_redirects=False)
    r.raise_for_status()
    d=r.json()
    if d.get('issuer')!=ISSUER:raise Problem('身份服务签发方不符。')
    return d

def verify_id(token,client,nonce):
    d=discovery()
    h=jwt.get_unverified_header(token)
    alg=h.get('alg')
    if alg not in ('RS256','ES256','EdDSA','PS256') or alg not in d.get('id_token_signing_alg_values_supported',[alg]):
        raise Problem('无法验证身份令牌签名算法。')
    response=requests.get(endpoint(d['jwks_uri']),timeout=12,allow_redirects=False)
    response.raise_for_status()
    keys=[k for k in response.json()['keys'] if k.get('kid')==h.get('kid') and k.get('use','sig')=='sig' and k.get('alg',alg)==alg]
    if len(keys)!=1: raise Problem('无法匹配OpenAI签名公钥。')
    claims=jwt.decode(token,jwt.PyJWK.from_dict(keys[0],algorithm=alg).key,algorithms=[alg],
        audience=client,issuer=ISSUER,options={'require':['iss','sub','aud','exp','iat']},leeway=20)
    if claims['iss']!=ISSUER or claims.get('azp',client)!=client or not claims['sub']:
        raise Problem('登录应用或账号不匹配。')
    if nonce is not None and not secrets.compare_digest(claims.get('nonce',''),nonce):
        raise Problem('登录校验失败，请重新授权。')
    return claims

def failure(code,status=0):
    if status==429 or 'usage_limit' in code:return '当前应用用量受限，请在ChatGPT的用量设置中查看。'
    if status==401 or code in ('invalid_grant','invalid_token'):return '登录已失效，请重新连接ChatGPT。'
    if status==403 or 'permission' in code:return '账号或工作区未允许此请求，请检查订阅授权和模型权限。'
    if status==400:return 'OpenAI未接受请求，请确认所选模型支持图像，并检查账号授权。'
    return 'OpenAI请求失败，请检查网络和授权后重试。'

def checked(response):
    if not 200<=response.status_code<300:
        try:
            e=response.json().get('error','')
            if isinstance(e,dict):e=e.get('code')
        except Exception:e=''
        if e in ('invalid_grant','invalid_refresh_token','token_expired','refresh_token_expired',
                 'refresh_token_invalidated','refresh_token_reused','invalid_client','invalid_token'):
            raise EndedGrant('登录已失效，请重新连接ChatGPT。')
        raise Problem(failure(str(e),response.status_code))
    return response

def exchange(**form):
    result=checked(requests.post(TOKEN,data={**form,'resource':API},timeout=25,allow_redirects=False)).json()
    if result.get('token_type','Bearer').lower()!='bearer' or not result.get('access_token'):
        raise Problem('授权返回不完整。')
    return result

def regid(raw):
    return hashlib.sha256(raw.encode()).hexdigest()[:32]

class Accounts:
    def __init__(self,folder):
        self.file=Path(folder)/'installation.json'
        self.lock=threading.RLock()
        self.sessions={}
        self.pending={}
        if self.file.exists():
            self.cfg=json.loads(self.file.read_text(encoding='utf8'))
        else:
            self.cfg={'host':uuid.uuid4().urn,'registrations':{}}
            self.save()

    def save(self):
        tmp=self.file.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.cfg),encoding='utf8')
        tmp.replace(self.file)

    def info(self,sid):
        with self.lock:
            p=self.sessions.get(sid,{})
            return dict(signed=bool(p),label=p.get('label',''),plan=USE in p.get('scope',[]),
                profiles=[{'key':k,'label':v['label']} for k,v in self.cfg['registrations'].items()],
                profile=p.get('key',''))

    def start(self,sid,uri,key=''):
        with self.lock:
            reg=self.cfg['registrations'].get(key)
            if key and not reg:raise Problem('找不到本机注册记录。')
            state,nonce,verifier=(secrets.token_urlsafe(n) for n in (32,32,64))
            cid=reg['client'] if reg else DYNAMIC
            args={'client_id':cid,'response_type':'code','scope':SCOPE,'resource':API,
                'ext_agent_host_id':self.cfg['host'],'state':state,'nonce':nonce,'redirect_uri':uri,
                'code_challenge_method':'S256','code_challenge':base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip('=')}
            if not reg:args['agent_name_hint']='TissueLab'
            elif key==self.sessions.get(sid,{}).get('key') and not self.info(sid)['plan']:
                args['prompt']='consent'
            self.pending[sid]=(time.time()+600,state,nonce,verifier,uri,cid)
            return ISSUER+'/api/accounts/authorize?'+urlencode(args)

    def callback(self,sid,query):
        with self.lock:
            attempt=self.pending.get(sid)
            if not attempt or time.time()>attempt[0] or not secrets.compare_digest(attempt[1],query.get('state','')):
                raise Problem('授权请求已过期或来源不匹配，请在原浏览器重新登录。')
            _,_,nonce,verifier,uri,previous=self.pending.pop(sid)
        if query.get('error') or not query.get('code'):raise Problem('授权未完成。可以继续在本地体验示例。')
        cid=query.get('client_id',previous)
        if not re.fullmatch(r'[A-Za-z0-9._~-]{3,240}',cid) or cid==DYNAMIC or previous not in (cid,DYNAMIC):
            raise Problem('应用注册信息不完整或发生变更。')
        k=regid(cid)
        with self.lock:
            reg=self.cfg['registrations'].setdefault(k,dict(client=cid,label='本机连接 '+str(len(self.cfg['registrations'])+1)))
            self.save()
        result=exchange(grant_type='authorization_code',code=query['code'],client_id=cid,code_verifier=verifier,redirect_uri=uri)
        identity=verify_id(result['id_token'],cid,nonce)
        sub=regid(identity['sub'])
        with self.lock:
            if reg.get('user',sub)!=sub:raise Problem('此连接属于其他账号，请选择新账号登录。')
            reg['user']=sub
            self.save()
            p=dict(client=cid,key=k,label=identity.get('email') or identity.get('name') or reg['label'],sub=sub,lock=threading.Lock())
            self.set_tokens(p,result)
            self.sessions[sid]=p

    def set_tokens(self,p,res):
        if 'scope' in res:p['scope']=res['scope'].split()
        p.update(token=res['access_token'],refresh=res.get('refresh_token',p.get('refresh')),expires=time.time()+int(res.get('expires_in',3600)))

    def bearer(self,sid,key):
        p=self.sessions.get(sid)
        if not p or p['key']!=key or USE not in p.get('scope',[]):raise Problem('请先登录并允许使用ChatGPT订阅额度。')
        with p['lock']:
            if self.sessions.get(sid) is not p:raise Problem('账号已切换，请重新开始任务。')
            if p['expires']<time.time()+55:
                if not p['refresh']:raise Problem('授权已到期，请重新登录。')
                try:
                    res=exchange(grant_type='refresh_token',client_id=p['client'],refresh_token=p['refresh'])
                    if res.get('id_token') and regid(verify_id(res['id_token'],p['client'],None)['sub'])!=p['sub']:
                        raise EndedGrant('刷新后身份不一致，请重新登录。')
                except EndedGrant:
                    with self.lock:
                        p.update(scope=[],token=None,refresh=None,expires=0)
                    raise
                self.set_tokens(p,res)
                if USE not in p.get('scope',[]):raise Problem('计划使用权限已变更。')
            return {'Authorization':'Bearer '+p['token']}

    def logout(self,sid):
        with self.lock:
            self.pending.pop(sid,None)
            p=self.sessions.pop(sid,None)
        if not p or not p.get('refresh'):return True
        with p['lock']:
            for pause in [0,1]:
                try:
                    time.sleep(pause)
                    url=endpoint(discovery()['revocation_endpoint'])
                    r=requests.post(url,data={'token':p['refresh'],'token_type_hint':'refresh_token','client_id':p['client']},timeout=10,allow_redirects=False)
                    if r.status_code==200:return True
                except Exception:pass
        return False

    def models(self,sid,key):
        r=checked(requests.get(API+'/models',headers=self.bearer(sid,key),timeout=25,allow_redirects=False)).json()
        return [options(m) for m in r.get('models',[])
            if m.get('visibility')=='list' and m.get('slug') and (not m.get('input_modalities') or 'image' in m['input_modalities'])]

    def account_limits(self,sid,model,headers=None):
        with self.lock:
            p=self.sessions.get(sid)
            if not p or not p.get('token'):return None
            bag=p.setdefault('limits',{})
            if headers is not None:
                observed=rate_snapshot(headers)
                if observed:bag[model]=observed
            data=bag.get(model)
            if data and data['expires']>time.time():return data
            return None

def parse_events(lines,cancel,record=None):
    fragments=[]
    for line in lines:
        if cancel.is_set():raise Problem('已取消。')
        if isinstance(line,bytes):line=line.decode('utf8')
        if not line.startswith('data:'):continue
        data=line[5:].strip()
        if not data or data=='[DONE]':continue
        obj=json.loads(data)
        event=obj.get('type','')
        if record and event in ('response.completed','response.failed','response.incomplete','error'):
            record((obj.get('response') or {}).get('usage') or obj.get('usage'))
        if event=='response.output_text.delta':
            fragments.append(obj['delta'])
            if len(fragments)>65000:raise Problem('建模参数过长，已停止。')
        if event=='response.completed':
            res=obj.get('response',{})
            if res.get('status','completed')!='completed':break
            body=''.join(fragments) or ''.join(c['text'] for m in res.get('output',[]) for c in m.get('content',[]) if c.get('type')=='output_text')
            if body.strip():return body
            raise Problem('模型没有返回可用的组织方案。请检查图片范围。')
        if event in ('error','response.failed','response.incomplete'):
            err=obj.get('response',{}).get('error') or obj.get('error') or obj
            raise Problem(failure(str(err.get('code',''))))
    raise Problem('未收到完整的模型结果，未执行建模。')

def inquire(accounts,sid,key,model,instructions,content,cancel,effort=None,record=None):
    if cancel.is_set():raise Problem('任务已取消。')
    payload={'model':model,'store':False,'stream':True,'instructions':instructions,
             'input':[{'role':'user','content':content}]}
    if effort:payload['reasoning']={'effort':effort}
    with requests.post(API+'/responses',headers=accounts.bearer(sid,key),json=payload,
                       stream=True,timeout=(15,240),allow_redirects=False) as r:
        accounts.account_limits(sid,model,getattr(r,'headers',{}))
        checked(r)
        return parse_events(r.iter_lines(),cancel,record)

