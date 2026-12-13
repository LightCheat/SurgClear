"""TissueLab on a single-user loopback server. Start with python server.py."""
import os, sys, time, threading, webbrowser, secrets, shutil, http.client, json
from pathlib import Path
from flask import Flask, request, session, redirect, send_file, jsonify, abort
from werkzeug.serving import make_server, WSGIRequestHandler
from werkzeug.exceptions import HTTPException
import mj_export
import model_save
from pipeline import BASE, Job, BLENDER, STYLES
from media import extract
from history import read_entry, archive, expose, import_old, PATTERN
from connection import Accounts, Problem, check_services

class Quiet(WSGIRequestHandler):
    def log(self,*a,**k):pass # callbacks and file identifiers never enter access logs

def make_app(root,port=8743,asset_dir=None):
    folder=Path(root).resolve()
    temp=folder/'inputs';outputs=Path(asset_dir).resolve() if asset_dir else folder/'asset'
    for dest in (temp,outputs):dest.mkdir(parents=True,exist_ok=True)
    import_old(outputs,folder/'projects')
    app=Flask(__name__)
    app.assets=outputs
    app.config.update(SECRET_KEY=secrets.token_bytes(32),MAX_CONTENT_LENGTH=250*1024**2,
        SESSION_COOKIE_HTTPONLY=True,SESSION_COOKIE_SAMESITE='Lax',SESSION_COOKIE_NAME='tl_'+str(port))
    auth=Accounts(folder)
    jobs={};sources={};catalogs={};conversions={}
    saving=set()
    lock=threading.RLock()
    app.agent=auth
    origin=f'http://127.0.0.1:{port}'
    def sid():return session['sid']
    def owner():return (sid(),auth.info(sid())['profile'])
    def active():
        with lock:
            return (any(j.status['state']=='running' for _,j in jobs.values()) or
                    any(c.status['state']=='running' for c in conversions.values()))
    def identitybusy():
        with lock:
            return any(key[0]==sid() and j.status['state']=='running' for key,j in jobs.values())
    def getjob(tag):
        record=jobs.get(tag)
        if not record or record[0]!=owner():abort(404)
        return record[1]
    def remove(tag):
        row=sources.pop(tag,None)
        if row and not row.get('archived'):shutil.rmtree(row['folder'],ignore_errors=True)
    def clean():
        with lock:
            for path in temp.iterdir():
                if path.is_dir() and len(path.name)==32 and all(c in '0123456789abcdef' for c in path.name) and time.time()-path.stat().st_mtime>3600:
                    if not active():
                        sources.pop(path.name,None)
                        shutil.rmtree(path,ignore_errors=True)
    app.sweep=clean
    @app.before_request
    def policy():
        if request.host!=origin[7:] or request.remote_addr!='127.0.0.1':abort(403)
        if request.method not in ('HEAD','GET'):
            if request.headers.get('Origin')!=origin or request.headers.get('X-TissueLab')!='1':abort(403)
        if request.headers.get('Sec-Fetch-Site') in ('cross-site','same-site') and request.path not in ('/','/auth/callback'):abort(403)
        if 'sid' not in session:session['sid']=secrets.token_hex(24)

    @app.after_request
    def headers(r):
        r.headers['Cache-Control']='no-store' if not request.path.startswith('/static/') else 'private, no-cache'
        r.headers['Referrer-Policy']='no-referrer'
        r.headers['X-Content-Type-Options']='nosniff'
        r.headers['Cross-Origin-Resource-Policy']='same-origin'
        r.headers['Content-Security-Policy']="default-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; img-src 'self' blob:; style-src 'self' 'unsafe-inline'; form-action 'self'"
        return r
    @app.errorhandler(Problem)
    def problem(e):return jsonify(error=str(e)),400
    @app.errorhandler(HTTPException)
    def http(e):return jsonify(error={413:'文件合计超过250MB。',404:'任务或素材已过期。',403:'请求必须来自本机网页。'}.get(e.code,'请求格式不正确。')),e.code
    @app.errorhandler(Exception)
    def other(e):return jsonify(error='处理失败，请检查网络、登录状态或素材格式。'),500

    @app.get('/')
    def index():return send_file(BASE/'static/index.html')
    @app.get('/health')
    def health():return jsonify(app='TissueLab',version=2,ready=True)
    @app.post('/api/services')
    def services():return jsonify(check_services())
    @app.get('/api/status')
    def status():
        return jsonify(**auth.info(sid()),blender=bool(BLENDER),notice=session.pop('notice',''),busy=active())

    @app.post('/api/auth')
    def signin():
        if identitybusy():raise Problem('请先等待任务完成或取消任务。')
        key=request.json.get('profile','')
        if auth.info(sid())['signed'] and key!=auth.info(sid())['profile']:raise Problem('更换账号前请先退出当前连接。')
        return jsonify(url=auth.start(sid(),origin+'/auth/callback',key))

    @app.get('/auth/callback')
    def callback():
        try:
            if identitybusy():raise Problem('任务正在运行，请稍后重新授权。')
            auth.callback(sid(),request.args)
            catalogs.pop(sid(),None)
            session['notice']='已连接ChatGPT。' if auth.info(sid())['plan'] else '已登录，但还没有授权使用ChatGPT订阅额度。'
        except Problem as e:session['notice']=str(e)
        except Exception:session['notice']='授权校验未完成。请检查本机能否访问auth.openai.com，或重新连接。'
        return redirect('/',303)
    @app.post('/api/logout')
    def logout():
        if identitybusy():raise Problem('请先等待任务完成或取消任务。')
        for tag,row in list(sources.items()):
            if row['sid']==sid():remove(tag)
        catalogs.pop(sid(),None)
        revoked=auth.logout(sid());session.clear()
        return jsonify(revoked=revoked)
    @app.get('/api/models')
    def models():
        key=auth.info(sid())['profile']
        choices=auth.models(sid(),key)
        if not choices:raise Problem('当前账号未列出可用的图像模型，请检查工作区权限。')
        catalogs[sid()]=(key,{m['id']:m['efforts'] for m in choices})
        return jsonify(models=choices)
    @app.get('/api/limits')
    def limits():
        return jsonify(rate=auth.account_limits(sid(),request.args.get('model','')))
    @app.post('/api/input')
    def upload():
        tag=secrets.token_hex(16);d=temp/tag;d.mkdir()
        try:
            frames=extract(request.files.getlist('media'),d)
        except Exception as e:
            shutil.rmtree(d,ignore_errors=True)
            if isinstance(e,(Problem,HTTPException)):raise
            raise Problem('无法解码素材，请确认图片或视频格式和尺寸。')
        sources[tag]={'sid':sid(),'frames':frames,'folder':d}
        return jsonify(tag=tag,frames=frames)
    def lookup(tag):
        row=sources.get(tag)
        if not row or row['sid']!=sid() or (row.get('profile') and row['profile']!=owner()[1]):abort(404)
        return row
    @app.get('/api/input/<tag>')
    def source(tag):return jsonify(tag=tag,frames=lookup(tag)['frames'])
    @app.get('/api/input/<tag>/<int:i>')
    def frame(tag,i):
        row=lookup(tag)
        if i>=len(row['frames']):abort(404)
        return send_file(row.get('views',row['folder'])/f'{i}.jpg')
    @app.post('/api/input/<tag>/clear')
    def clear(tag):
        lookup(tag)
        if identitybusy():raise Problem('请先等待当前建模结束。')
        remove(tag)
        return jsonify(done=True)

    @app.post('/api/jobs')
    def start():
        data=request.json
        key=owner()
        try:
            quality=data['quality'];width=float(data['width']);crop=int(data.get('crop',0))
            if quality not in STYLES or not 10<=width<=600 or not 0<=crop<=25:raise ValueError
        except (TypeError,ValueError,KeyError):raise Problem('请检查建模参数。')
        opts=dict(quality=quality,width=width,demo=data.get('demo') is True,vessels=data.get('vessels') is True,
                  fillGaps=data.get('fillGaps') is True)
        row=None
        opts['mode']='demo' if opts['demo'] else data.get('mode','standard')
        if not opts['demo']:
            if opts['mode'] not in ('standard','direct'):raise Problem('请选择可用的建模方式。')
            if opts['mode']=='direct' and data.get('directConsent') is not True:
                raise Problem('直接建模需要额外的时间和Token，请先确认。')
            if not auth.info(sid())['plan']:raise Problem('请先连接ChatGPT并允许使用订阅额度。')
            if data.get('consent') is not True:raise Problem('请确认发送范围及使用权限。')
            model=data.get('model')
            client,choices=catalogs.get(sid(),('',set()))
            if client!=key[1] or model not in choices:raise Problem('请刷新模型列表并选择账号可用的模型。')
            effort=data.get('effort','high' if 'high' in choices[model] else '')
            if effort and effort not in choices[model]:raise Problem('当前账号的此模型不支持所选推理强度，请刷新列表。')
            row=lookup(data.get('tag',''))
            order=data.get('order')
            if not order or not isinstance(order,list) or len(order)>8 or not all(type(i)==int and 0<=i<len(row['frames']) for i in order) or len(set(order))!=len(order):
                raise Problem('请检查已选帧。')
            opts.update(account=key[1],model=model,crop=crop,note=str(data.get('note',''))[:650],
                        order=order,effort=effort,review=opts['mode']=='direct' or data.get('review') is True)
        with lock:
            if active():raise Problem('本机Blender正在处理其他任务。')
            if shutil.disk_usage(outputs).free < 1024**3:raise Problem('可用空间不足1GB，请先释放空间再建模。')
            dest,meta=archive(outputs,row,opts,key[1])
            tag=dest.name
            job=Job(dest,opts,meta)
            jobs[tag]=(key,job)
            threading.Thread(target=job.run,args=(auth,sid()),daemon=True).start()
        return jsonify(tag=tag)
    def visible(tag):
        meta=read_entry(outputs,tag,owner()[1])
        if not meta:abort(404)
        return expose(meta,jobs[tag][1] if tag in jobs else None)
    @app.get('/api/history')
    def history():
        records=[]
        profile=owner()[1]
        for d in sorted(outputs.iterdir(),reverse=True):
            meta=read_entry(outputs,d.name,profile)
            if not meta:continue
            item=expose(meta,jobs[d.name][1] if d.name in jobs else None)
            item['saved']=model_save.saved_models(d)
            if item.get('usage'):item['usage']={k:v for k,v in item['usage'].items() if k!='steps'}
            records.append(item)
        return jsonify(records=records)
    @app.post('/api/history/<tag>/restore')
    def restore(tag):
        meta=read_entry(outputs,tag,owner()[1])
        if not meta or not meta.get('frames'):abort(404)
        folder=outputs/tag
        views=folder/'images'/'frames'
        if not all((views/f'{i}.jpg').is_file() for i in range(len(meta['frames']))):
            raise Problem('已归档的画面不完整。')
        token=secrets.token_hex(16)
        sources[token]=dict(sid=sid(),profile=owner()[1],frames=meta['frames'],folder=folder,
                           views=views,archived=True)
        return jsonify(tag=token,frames=meta['frames'],settings=meta['settings'])
    @app.get('/api/jobs/<tag>')
    def jobstatus(tag):
        item=visible(tag)
        item['saved']=model_save.saved_models(outputs/tag)
        return jsonify(item)
    @app.post('/api/jobs/<tag>/cancel')
    def cancel(tag):
        j=getjob(tag)
        if j.status['state']=='running':j.stop.set()
        return jsonify(done=True)
    def model_source(tag):
        item=visible(tag)
        if item['state']!='done':abort(404)
        source=outputs/tag/item['filename']
        if source.is_symlink() or not source.is_file():abort(404)
        return source
    @app.post('/api/jobs/<tag>/save')
    def save_result(tag):
        source=model_source(tag)
        with lock:
            if tag in saving:raise Problem('该工程正在保存中。')
            task=conversions.get(tag)
            if task and task.status['state']=='running':raise Problem('请等待 MuJoCo 转换完成后再保存。')
            saving.add(tag)
        try:
            return jsonify(saved=model_save.save_models(source))
        finally:
            with lock:saving.discard(tag)
    @app.post('/api/jobs/<tag>/folder')
    def show_folder(tag):
        source=model_source(tag)
        model_save.open_folder(source.parent)
        return jsonify(opened=True)
    @app.route('/api/jobs/<tag>/mujoco',methods=['GET','POST'])
    def convert(tag):
        source=model_source(tag)
        with lock:
            task=conversions.get(tag)
            if task and task.status['state']=='running':return jsonify(task.status)
            ready=mj_export.ready(source)
            if ready:return jsonify(ready)
            if request.method!='POST':
                if task and task.status['state']=='error':return jsonify(task.status)
                return jsonify(state='idle')
            if tag in saving:raise Problem('请等待模型保存完成后再转换。')
            if not BLENDER:raise Problem('未找到 Blender，请检查 BLENDER_EXE。')
            if active():raise Problem('本机正在建模或转换，请稍后重试。')
            if shutil.disk_usage(outputs).free < 1024**3:raise Problem('请先释放至少 1 GB 磁盘空间。')
            task=conversions[tag]=mj_export.Conversion(source,BLENDER)
            threading.Thread(target=task.run,daemon=True).start()
            return jsonify(task.status),202
    @app.get('/api/jobs/<tag>/mujoco/<name>')
    def converted_file(tag,name):
        source=model_source(tag)
        ready=mj_export.ready(source)
        if not ready:abort(404)
        folder=source.parent/'mujoco'
        if name=='preview.png' and ready['preview']:return send_file(folder/name)
        if name=='download.zip':
            return send_file(folder/mj_export.ARCHIVE,as_attachment=True,download_name=f'TissueLab_{tag}_MuJoCo.zip')
        abort(404)
    @app.post('/api/jobs/<tag>/mujoco/open')
    def launch_mujoco(tag):
        source=model_source(tag)
        if not mj_export.ready(source):abort(404)
        mj_export.open_viewer(source)
        return jsonify(opened=True)
    @app.get('/api/jobs/<tag>/<name>')
    def download(tag,name):
        item=visible(tag)
        if item['state']!='done':abort(404)
        if name in ('TissueLab.blend',item['filename']):name=item['filename']
        elif name not in ('plan.json','front.png','clay.png','side.png','metrics.json','preview.bin','geometry.txt'):abort(404)
        f=outputs/tag/name
        if not f.is_file() or f.is_symlink() or f.resolve().parent!=(outputs/tag).resolve():abort(404)
        return send_file(f,as_attachment=name.endswith(('.blend','.json','.txt')),download_name=name)
    return app

def existing(port):
    conn=http.client.HTTPConnection('127.0.0.1',port,timeout=1.3)
    try:
        conn.request('GET','/health')
        res=conn.getresponse()
        if res.status!=200:return False
        health=json.loads(res.read(256))
        return health.get('app')=='TissueLab' and health.get('version')==2 and health.get('ready') is True
    except (OSError,http.client.HTTPException,ValueError,AttributeError):
        return False
    finally:
        conn.close()

def main():
    if os.name=='posix':os.umask(0o077)
    try:
        port=int(os.environ.get('TISSUELAB_PORT',8744))
        if not 1<=port<=65535:raise ValueError
    except ValueError:
        raise SystemExit('TISSUELAB_PORT 必须为 1 到 65535 之间的整数。')
    url=f'http://127.0.0.1:{port}/'
    if existing(port):
        print('TissueLab is already running at '+url,flush=True)
        if '--no-browser' not in sys.argv:webbrowser.open(url)
        return
    app=make_app(BASE/'local',port,BASE/'asset')
    try:
        server=make_server('127.0.0.1',port,app,threaded=True,request_handler=Quiet)
    except SystemExit as exc:
        if exc.code==1:
            print(f'无法监听 127.0.0.1:{port}，可设置 TISSUELAB_PORT 选择其他端口。',file=sys.stderr)
        raise
    def clean():
        while True:
            app.sweep()
            time.sleep(300)
    threading.Thread(target=clean,daemon=True).start()
    print('TissueLab  '+url+'   |   Ctrl+C to stop',flush=True)
    if '--no-browser' not in sys.argv:threading.Timer(.75,webbrowser.open,args=[url]).start()
    server.serve_forever()
if __name__=='__main__':main()


