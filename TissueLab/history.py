"""One modelling request corresponds to one permanent directory, reserved before inference."""
from pathlib import Path
from datetime import datetime
import json, re, shutil, secrets, os, time, threading

disk=threading.RLock()
from connection import Problem

PATTERN=re.compile(r'\d{8}_\d{6}(?:_\d+)?')
BAD=re.compile(r'[<>:"/\\|?*\x00-\x1f\x7f]')
def clean_name(name):
    clean=BAD.sub('_',str(name).replace('\\','/').rsplit('/',1)[-1]).strip(' .')
    if not clean:clean='未命名'
    if re.match(r'^(?:aux|nul|prn|con|com[0-9]|lpt[0-9])(?:\.|$)',clean,re.I):clean='_'+clean
    p=Path(clean)
    # Linux limits filenames by bytes. Leave room for a serial number and the
    # timestamped .blend filename, including when the source uses UTF-8.
    stem=p.stem[:88].encode('utf-8')[:220].decode('utf-8','ignore').rstrip(' .')
    return stem+p.suffix[:10]

def save_json(file,value):
    tmp=file.with_name(file.name+'.'+secrets.token_hex(4)+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    with disk:
        for i in range(9):
            try:
                os.replace(tmp,file)
                return
            except PermissionError:
                if i==8:raise
                time.sleep(.02*(i+1))

def reserve(parent,stamp=None):
    stamp=stamp or datetime.now().strftime('%Y%m%d_%H%M%S')
    for n in range(1,10000):
        name=stamp if n==1 else stamp+'_'+str(n).zfill(2)
        folder=parent/name
        try:folder.mkdir()
        except FileExistsError:continue
        (folder/'images').mkdir();(folder/'videos').mkdir()
        return folder
    raise Problem('时间戳冲突，请重新提交。')

def archive(parent,row,opts,profile):
    dest=reserve(parent)
    try:
        opts['account']=profile
        frames=row['frames'] if row else []
        if row:
            for name in ('images','videos'):
                shutil.copytree(row['folder']/name,dest/name,dirs_exist_ok=True)
            views=dest/'images'/'frames'
            views.mkdir()
            for f in frames:
                key=str(f['index'])+'.jpg'
                shutil.copyfile(row.get('views',row['folder'])/key,views/key)
            opts['files']=[views/f'{i}.jpg' for i in opts['order']]
            main=frames[opts['order'][0]]['source']
        else:main='腹腔镜示例.png'
        title=Path(clean_name(main)).stem[:75].rstrip(' .') or '组织'
        name=title+'_'+dest.name+'.blend'
        metadata=dict(tag=dest.name,created=datetime.now().astimezone().isoformat(timespec='seconds'),
            owner='' if opts['demo'] else profile,main=main,filename=name,frames=frames,
            settings={k:opts[k] for k in ('demo','quality','width','vessels','fillGaps','model','effort','note','mode','crop','order','review') if k in opts},
            status={'state':'running','message':'准备建模','progress':1})
        save_json(dest/'history.json',metadata)
        return dest,metadata
    except Exception:
        shutil.rmtree(dest,ignore_errors=True)
        raise

def import_old(parent,legacy):
    if not legacy.is_dir():return
    for src in sorted(legacy.iterdir()):
        if not re.fullmatch(r'\d{8}-\d{6}-[0-9a-f]{12}',src.name):continue
        if not all((src/f).is_file() for f in ['TissueLab.blend','metrics.json','front.png','side.png','clay.png','preview.bin']):continue
        stamp=src.name[:15].replace('-','_')
        if any((p/'history.json').exists() and src.name in (p/'history.json').read_text('utf-8') for p in parent.glob(stamp+'*')):continue
        folder=reserve(parent,stamp)
        try:
            name='旧版工程_'+folder.name+'.blend'
            for f in ['metrics.json','config.json','front.png','side.png','clay.png','preview.bin','plan.json','TissueLab.blend']:
                if (src/f).is_file():shutil.copyfile(src/f,folder/(name if f.endswith('.blend') else f))
            settings=json.loads((src/'config.json').read_text('utf8')) if (src/'config.json').exists() else {}
            status=dict(state='done',progress=100,message='旧版工程',metrics=json.loads((src/'metrics.json').read_text('utf8')),
                        summary='旧版工程未记录原始素材与Token消耗。',usage=None)
            save_json(folder/'history.json',dict(tag=folder.name,legacy=src.name,owner='',main='旧版工程',
                created=datetime.strptime(stamp,'%Y%m%d_%H%M%S').isoformat(),filename=name,frames=[],
                settings=dict(width=settings.get('width',128),mode='legacy'),status=status))
        except (OSError,ValueError,TypeError):
            shutil.rmtree(folder,ignore_errors=True)

def read_entry(parent,tag,profile):
    if not PATTERN.fullmatch(tag):return
    d=parent/tag
    if not d.is_dir() or d.is_symlink() or d.resolve().parent!=parent.resolve():return
    try:
        with disk:
            data=json.loads((d/'history.json').read_text('utf8'))
        if data.get('owner') not in ('',profile) or data['tag']!=tag:return
        if BAD.search(data['filename']) or data['filename'].startswith('.') or not data['filename'].endswith('.blend'):return
        if not isinstance(data.get('status'),dict) or not isinstance(data.get('settings'),dict):return
        return data
    except (OSError,ValueError,TypeError,AttributeError,KeyError):return

def expose(meta,job=None):
    s=dict(job.status if job else meta['status'])
    if not job and s['state']=='running':
        s.update(state='interrupted',message='上次任务中断，可重新使用原素材。')
    return {**s,**{k:meta[k] for k in ['tag','main','filename','created','settings']},
            'canRestore':bool(meta.get('frames')),'demo':meta['settings'].get('demo',False)}

