"""The server launches only bundled scripts. Model output crosses the boundary as checked data."""
import sys, os, subprocess, threading, shutil, time, json, math
from pathlib import Path
from connection import Problem,inquire
from plan import BASE,parse
from media import images
from history import save_json
from meter import aggregate, counts
import re

def find_blender():
    paths=[os.environ.get('BLENDER_EXE'),shutil.which('blender')]
    if sys.platform.startswith('linux'):
        paths.extend([Path.home()/'.local/bin/blender','/usr/local/bin/blender',
                      '/usr/bin/blender','/snap/bin/blender','/opt/blender/blender'])
    elif os.name=='nt':
        for p in [Path('C:/workspace/Blender'),Path('C:/Program Files/Blender Foundation'),Path.home()/'AppData/Local/Programs/Blender Foundation']:
            paths+=sorted(p.glob('*/blender.exe'),reverse=True)
    elif sys.platform=='darwin':
        paths.append('/Applications/Blender.app/Contents/MacOS/Blender')
    for candidate in paths:
        if candidate:
            path=Path(candidate).expanduser()
            if path.is_file() and os.access(path,os.X_OK):
                # Snap dispatches by executable name, so preserve symlinks.
                return str(path.absolute())
    return None

BLENDER=find_blender()
STYLES={'fast':(6,800,6),'normal':(4,1280,16),'fine':(3,1600,36)}
def dump(file,data):file.write_text(json.dumps(data,ensure_ascii=False,allow_nan=False),encoding='utf-8')

class Job:
    def __init__(self,folder,opts,record=None):
        self.folder=folder
        self.record=record
        self.calls=[]
        self.started=time.monotonic()
        self.filename=record['filename'] if record else 'TissueLab.blend'
        self.demo=bool(opts.get('demo'))
        self.opts=opts
        self.stop=threading.Event()
        self.status=dict(state='running',progress=1,message='准备本地工作区')
    def update(self,value,msg,state='running',**kw):
        self.status=dict(progress=value,message=msg,state=state,usage=aggregate(self.calls,self.demo),
                         seconds=round(time.monotonic()-self.started,1),**kw)
        self.persist()
    def persist(self):
        if self.record is not None:
            self.record['status']=self.status
            save_json(self.folder/'history.json',self.record)
    def account_call(self,phase):
        row=dict(phase=phase,**counts(None))
        self.calls.append(row)
        def record(usage):
            row.update(counts(usage))
            self.status={**self.status,'usage':aggregate(self.calls)}
            self.persist()
        record(None)
        return record
    def check(self):
        if self.stop.is_set():raise Problem('任务已取消。')

    def launch(self,args,folder,timeout,title):
        self.check()
        start=time.monotonic()
        with (folder/'engine.log').open('ab') as output:
            p=subprocess.Popen(args,cwd=BASE,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            try:
                while p.poll() is None:
                    self.check()
                    if time.monotonic()-start>timeout:raise Problem(title+'超时，请选择快速模式重试。')
                    self.stop.wait(.3)
            finally:
                if p.poll() is None:
                    p.kill();p.wait()
            if p.returncode:raise Problem(title+'未完成，请尝试简化结构或在任务目录查看engine.log。')

    def mesh(self,plan,config,trial=False):
        dest=self.folder/'trial' if trial else self.folder
        dest.mkdir(exist_ok=True)
        program=isinstance(plan,str)
        if program:
            (dest/'geometry.txt').write_text(plan,encoding='utf8')
        else:dump(dest/'plan.json',plan)
        dump(dest/'config.json',dict(config,trial=trial,pitch=7 if trial else config['pitch']))
        self.update(26 if trial else 56,'采样自由曲面，检查网格封闭性' if program else '构造闭合体块、沟槽和血管，检查网格边界')
        self.launch([sys.executable,str(BASE/('freeform.py' if program else 'sculpt.py')),str(dest)],dest,600,'生成三维网格')
        self.update(35 if trial else 74,'Blender正在试渲染' if trial else 'Blender正在生成工程、正面图、侧视图和白模')
        self.launch([BLENDER,'-b','--factory-startup','--disable-autoexec','-t',str(min(12,os.cpu_count() or 4)),
             '--python-exit-code','1','-P',str(BASE/'render.py'),'--',str(dest)],dest,1800,'Blender渲染')
        expected=['draft.png'] if trial else ['front.png','side.png','clay.png','metrics.json','preview.bin',self.filename]
        if any(not (dest/f).is_file() or (dest/f).stat().st_size<10 for f in expected):
            raise Problem('Blender没有写出完整的结果，请检查剩余磁盘空间。')
        shutil.rmtree(dest/'shapes',ignore_errors=True)

    def design(self,content,raw,ask,config):
        def strip(text):
            code=re.sub(r"^```(?:python|py)?\s*|\s*```$","",text.strip(),flags=re.I)
            if code.strip().startswith('REJECT'):raise Problem('没有辨识到可建模的人体组织，请更换素材。')
            return code
        code=strip(raw)
        trial=self.folder/'trial'
        try:
            self.mesh(code,config,True)
        except Problem:
            self.check()
            report=trial/'diagnostic.txt'
            if not report.exists():raise
            err=report.read_text('utf8')[:160]
            self.update(30,'初版曲面未通过检查，正在修正代码')
            fix=content+[{'type':'input_text','text':'前一次程序未通过本地检查。错误为'+err+'。请修改后给出完整程序。前次程序如下\n'+code}]
            code=strip(ask(fix,'曲面修复'))
            shutil.rmtree(trial,ignore_errors=True)
            self.mesh(code,config,True)
        self.tested=code
        self.update(45,'直接建模 · 对照主图和本地试渲染重新修形')
        draft,_=images([trial/'draft.png'],0)
        augmented=content+[{'type':'input_text','text':'最后一张为试渲染，与第一幅做比较并修正。只输出完整程序。原程序如下\n'+code}]+draft
        return strip(ask(augmented,'对照修形'))
    def run(self,auth,sid):
        opts=self.opts
        try:
            self.check()
            if not BLENDER:raise Problem('找不到Blender，请设置BLENDER_EXE后重新启动。')
            pitch,size,samples=STYLES[opts['quality']]
            config=dict(filename=self.filename,width=opts['width'],ratio=4/3,pitch=pitch,size=size,samples=samples,vessels=opts['vessels'],
                        fillGaps=opts.get('fillGaps',False))
            if opts['demo']:
                plan=json.loads((BASE/'sample.json').read_text('utf-8'))
            else:
                self.update(6,'整理已选择的画面')
                content,ratio=images(opts['files'],opts['crop'])
                config.update(ratio=ratio,size=round(min(size,size*ratio*1.35)))
                direct=opts.get('mode')=='direct'
                instructions=(BASE/('direct_prompt.txt' if direct else 'planner.txt')).read_text(encoding='utf-8')
                if direct:
                    instructions+='\n精度档位为'+opts['quality']+'。请输出可以完整采样的曲面代码，尤其注意端面和背面。'
                else:
                    instructions+='\n'+{
                        'fast':'快速预览。保留最显著的外轮廓和深度，建议30至75个造型操作。',
                        'normal':'标准建模。补充局部小叶、沟槽和渐变色，建议70至150个造型操作。',
                        'fine':'精细建模。除主体外，重点刻画可辨认的小叶轮廓、皱襞转折和血管分叉。复杂场景可用150至360个操作，简单场景不要照凑数量。'
                    }[opts['quality']]
                content.insert(0,{'type':'input_text','text':f"主视宽高比{ratio:.3f}，宽度{opts['width']}mm。首图主视，余图辅助。血管开关{opts['vessels']}。造型笔记："+opts['note']})
                def ask(parts,phase):
                    self.check()
                    return inquire(auth,sid,opts['account'],opts['model'],instructions,parts,self.stop,
                                   effort=opts.get('effort') or None,record=self.account_call(phase))
                self.update(13,'ChatGPT正在为本组画面编写三维曲面代码' if direct else 'ChatGPT正在分析组织轮廓、层次与遮挡')
                raw=ask(content,'直接造型' if direct else '结构分析')
                if direct:
                    plan=self.design(content,raw,ask,config)
                else:
                    plan=parse(raw)
                    if opts['review']:
                        self.mesh(plan,config,True)
                        self.update(45,'ChatGPT正在对照主视角和试渲染，校正建模参数')
                        draft,_=images([self.folder/'trial'/'draft.png'],0)
                        augmented=content+[{'type':'input_text','text':'以下为旧方案，末图是本地试渲染。按主视图校正，返回完整JSON。'+raw}]+draft
                        plan=parse(ask(augmented,'试渲染校正'))
            try:
                self.mesh(plan,config)
            except Problem:
                self.check()
                if not isinstance(plan,str) or not getattr(self,'tested',None) or plan==self.tested:raise
                shutil.rmtree(self.folder/'shapes',ignore_errors=True)
                self.warning='校正版未通过建模检查，已采用通过试渲染的初版。'
                self.mesh(self.tested,config)
            if isinstance(plan,str):
                plan=json.loads((self.folder/'plan.json').read_text('utf8'))
                if getattr(self,'warning',''):plan['summary']+=' '+self.warning
            self.check()
            metrics=json.loads((self.folder/'metrics.json').read_text())
            if config['fillGaps']:
                plan['summary']+=(' 已生成可隐藏的层间补形。' if metrics.get('filled') else
                                  ' 未检测到可补形的有效间隙或连续底层，保留原网格。')
            self.update(100,'建模完成','done',metrics=metrics,summary=plan['summary'],demo=opts['demo'])
        except Problem as e:self.update(0,str(e),'cancelled' if self.stop.is_set() else 'error')
        except OSError:self.update(0,'网络或本地读写失败，请检查OpenAI连接与磁盘空间。','error')
        except Exception:self.update(0,'未能处理模型回复或场景数据，请检查输入并重试。','error')
        finally:
            if self.stop.is_set():
                self.update(0,'已取消本地任务。已经发送的请求可能仍会计入用量。','cancelled')
            self.opts={}
            for subdir in ('trial','shapes'):
                shutil.rmtree(self.folder/subdir,ignore_errors=True)

