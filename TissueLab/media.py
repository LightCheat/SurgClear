"""Decode user-approved inputs locally. No remote URLs or original files enter an AI request."""
from pathlib import Path
import io, base64, warnings
import cv2, numpy as np
from PIL import Image, ImageOps
from connection import Problem
cv2.setNumThreads(2)

def still(raw):
    with warnings.catch_warnings():
        warnings.filterwarnings('error',category=Image.DecompressionBombWarning)
        with Image.open(raw,formats=['JPEG','PNG','WEBP','BMP']) as im:
            if min(im.size)<96 or im.width*im.height>35000000:raise Problem('图片短边需至少96像素，总像素不超过3500万。')
            im=ImageOps.exif_transpose(im)
            im.thumbnail((1440,1440),Image.Resampling.LANCZOS)
            return Image.fromarray(np.asarray(im.convert('RGB')))

def video(path):
    # A local ordinary media file only. Do not let the video backend open text playlists.
    with path.open('rb') as stream:h=stream.read(32)
    if h[4:8] not in (b'ftyp',b'wide',b'mdat',b'moov',b'free') and h[:4] not in (b'RIFF',b'\x1aE\xdf\xa3'):
        raise Problem('视频封装无法识别，请使用MP4、MOV、AVI、WebM或MKV。')
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG)
    try:
        count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not 1<=count<=10000000 or not 0<fps<=500 or cap.get(3)*cap.get(4)>35000000:
            raise Problem('无法读取视频帧率、尺寸或时长。请尝试H.264编码的MP4。')
        choices=[]
        for indexes in np.array_split(np.unique(np.linspace(0,count-1,min(count,32)).astype(int)),min(8,count)):
            best=-1;pick=None
            for n in indexes:
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(n))
                ok,frame=cap.read()
                if not ok:continue
                sm=cv2.resize(frame,(224,144),interpolation=cv2.INTER_AREA)
                gray=cv2.cvtColor(sm,cv2.COLOR_BGR2GRAY)
                score=np.log1p(cv2.Laplacian(gray,cv2.CV_32F).var())*np.mean((gray>16)&(gray<241))
                if score>best:pick=frame,int(n);best=score
            if pick is not None:
                im=Image.fromarray(cv2.cvtColor(pick[0],cv2.COLOR_BGR2RGB))
                im.thumbnail((1440,1440))
                choices.append((im,f'{pick[1]/fps:.1f}s'))
        if not choices:raise Problem('没有可解码的画面。')
        return choices
    finally:cap.release()

def extract(files,folder):
    from history import clean_name
    if not 1<=len(files)<=8:raise Problem('请选择1至8个图片或视频文件。')
    for sub in ('images','videos'):(folder/sub).mkdir()
    results=[];seen=set()
    budget=min(8,32//len(files))
    for n,upload in enumerate(files):
        name=clean_name(upload.filename)
        ext=Path(name).suffix.lower()
        video_input=ext in ('.mp4','.mov','.avi','.mkv','.webm','.m4v')
        if not video_input and ext not in ('.png','.jpg','.jpeg','.webp','.bmp'):raise Problem('不支持的文件格式。')
        category='videos' if video_input else 'images'
        serial=1;stem=Path(name).stem
        while name.casefold() in seen:
            serial+=1;name=stem[:81]+'_'+str(serial)+ext
        seen.add(name.casefold())
        path=folder/category/name
        upload.save(path)
        if video_input:
            captures=video(path)
            if len(captures)>budget:
                captures=[captures[i] for i in np.linspace(0,len(captures)-1,budget).round().astype(int)]
        else:captures=[(still(path),'图 '+str(n+1))]
        for im,label in captures:
            i=len(results)
            im.save(folder/f'{i}.jpg',quality=95)
            results.append(dict(index=i,label=label,width=im.width,height=im.height,source=name,
                                group=category,fileIndex=n))
    return results

def images(files,crop):
    result=[]
    for file in files:
        with Image.open(file) as im:
            view=im.crop((0,0,im.width,round(im.height*(1-crop/100))))
            if not result:ratio=view.width/view.height
            buf=io.BytesIO()
            view.save(buf,'JPEG',quality=92)
            result.append({'type':'input_image','image_url':'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode('ascii')})
    if not .42<=ratio<=2.9:raise Problem('主视角过窄或过宽，请先裁剪到常见画幅。')
    return result,ratio

