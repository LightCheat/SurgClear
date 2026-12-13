import {viewer} from './viewer.js'
const $=id=>document.getElementById(id), store=sessionStorage
const usage='<a href="https://chatgpt.com/settings/usage" target="_blank" rel="noopener">管理用量 ↗</a>'
let user={},source=null,order=[],quality='normal',result='',running='',busy=false,load3D,toastTimer,loaded=false
let epoch=0,loading=false,mode='standard',catalog=[],lastUsage=null,rate=null,rateTimeout,preferred={},allRecords=[]
function toast(text){$('toast').textContent=text;$('toast').hidden=false;clearTimeout(toastTimer);toastTimer=setTimeout(()=>$('toast').hidden=true,6200)}
async function api(path,data){
  const options=data===undefined?{}:{method:'POST',headers:{'X-TissueLab':'1'},body:data}
  if(data!==undefined&&!(data instanceof FormData)){options.headers['Content-Type']='application/json';options.body=JSON.stringify(data)}
  let res
  try{res=await fetch('/api/'+path,options)}catch{throw Error('本地服务没有响应，请确认启动窗口仍在运行。')}
  let val=await res.json()
  if(!res.ok)throw Error(val.error||'请求失败。')
  return val
}
const trap=fn=>async(...args)=>{try{await fn(...args)}catch(e){toast(e.message)}}
function dialog(title,html){
  $('content').innerHTML='<h2></h2>'+html;$('content').firstChild.textContent=title
  if(!$('modal').open)$('modal').showModal()
}
function action(label,callback,primary=false){
  let b=document.createElement('button');b.textContent=label;if(primary)b.className='primary'
  b.onclick=trap(async()=>{b.disabled=true;$('modal').close();await callback()})
  $('content').append(b);return b
}
$('close').onclick=()=>$('modal').close()
$('help').onclick=()=>dialog('使用说明','<p>1. 上传同一场景的图片或视频，可混选最多8个文件，合计不超过250MB。视频在本机按时间分段筛选清晰帧，不使用音频。</p><p>2. 点击缩略图指定主视角，取消勾选即可排除画面。可裁去底部界面。上传前先去标识化。</p><p>3. 设置主视野宽度。无标尺时尺寸和背面只能估计。精细模式沿用示例工程的网格间距与渲染参数。</p><p>4. 本机的Blender负责生成实体与渲染。时间轴第1、2、3帧对应三个机位。完整工程保存在程序目录的asset的时间戳目录里。历史记录可查看结果、复用素材。</p><p>默认浮空建模，保留层间空隙。勾选“填补层间空隙”后，本机会单独生成可隐藏的补形网格，不额外请求模型。补形与组织的隐藏面可能交叠。</p><p>5. 点击“保存”，将 Blender 工程和已转换的 MuJoCo 场景一起打包到当前历史目录。再次保存将更新同一个模型包。</p><p>6. 结果下方点击“转换为 MuJoCo”。本机打包场景、组织网格和贴图。转换后点击 MuJoCo 标签可查看实际渲染，下载 ZIP 后请完整解压再打开 scene.xml。场景用于静态展示，未启用接触或软组织变形。</p><p>本地示例只重放预设形状，不发送素材或使用额度。真实素材需由本人授权订阅。'+usage+'</p>')
function setFill(enabled){
  $('fillGaps').checked=enabled===true
  $('fillStatus').textContent=$('fillGaps').checked?'生成独立补形':'浮空建模'
}
$('fillGaps').onchange=()=>setFill($('fillGaps').checked)
function persist(){
  store.setItem('form',JSON.stringify({source:source?.tag,order,quality,mode,model:$('model').value,effort:$('effort').value,useModelDefault:!!$('model').value&&!$('effort').value,width:$('width').value,note:$('note').value,fillOptIn:$('fillGaps').checked,vessels:$('vessels').checked,review:$('review').checked,crop:$('crop').value}))
}
async function login(profile=''){
  persist()
  const {url}=await api('auth',{profile})
  if(new URL(url).origin!=='https://auth.openai.com')throw Error('授权地址异常。')
  location.assign(url)
}
function account(){
  if(user.signed){
    dialog('ChatGPT连接','<p id="who"></p><p>'+(user.plan?'已获准使用ChatGPT订阅额度。':'尚未授权使用订阅额度。')+' '+usage+'</p><p>凭据只保留在本机服务内存中。退出不会删除已导出的本地工程。</p>')
    $('who').textContent=user.label
    if(!user.plan)action('授权订阅用量',()=>login(user.profile),true)
    action('退出当前账号',async()=>{
      const res=await api('logout',{})
      store.clear();if(!res.revoked)store.setItem('logout','已在本机退出，未确认远程撤销。可在ChatGPT设置中断开此应用。')
      location.reload()
    })
  }else{
    dialog('使用ChatGPT登录','<p>通过OpenAI官方页面登录并单独授权。符合条件的请求将使用你的ChatGPT订阅额度或可用积分，无需输入API密钥。</p><p>登录不会自动发送图像。'+usage+'</p>')
    for(const profile of user.profiles||[])action('继续使用'+profile.label,()=>login(profile.key))
    action(user.profiles?.length?'使用其他ChatGPT账号':'Continue with ChatGPT',()=>login(),true)
  }
  const test=document.createElement('button'),report=document.createElement('p')
  test.textContent='检查OpenAI连接'
  report.setAttribute('role','status')
  test.onclick=async()=>{
    test.disabled=true
    report.textContent='正在检查登录和模型服务，不发送凭据或素材…'
    try{
      const r=await api('services',{})
      report.textContent='登录服务'+(r.identity?'可达':'未连通')+' · 模型服务'+(r.models?'可达':'未连通')+'。'+(r.identity&&r.models?'网络正常，实际使用权限以账号授权为准。':'请检查本机到auth.openai.com和api.openai.com的连接。')
    }catch(e){report.textContent=e.message}
    finally{test.disabled=false}
  }
  $('content').append(test,report)
}
$('account').onclick=account
async function models(){
  const active=$('model').value,prior=active||preferred.model
  const effort=active?$('effort').value:(preferred.effort||(preferred.useModelDefault?'':undefined))
  $('model').replaceChildren(new Option('正在读取可用模型…',''))
  try{
    const r=await api('models')
    catalog=r.models
    $('model').replaceChildren(...catalog.map(m=>new Option(m.name,m.id)))
    if(catalog.some(m=>m.id===prior))$('model').value=prior
    setEffort($('model').value===prior?effort:undefined)
  }catch(e){$('model').replaceChildren(new Option('暂时不可用，点击刷新',''));toast(e.message)}
  sync()
}
$('refresh').onclick=models
function sync(){
  $('runText').textContent=busy?'建模中…':!source?'选择素材':!user.plan?'连接ChatGPT建模':'开始建模'
  $('run').disabled=busy||loading||!loaded||!!(source&&!user.blender)||!!(source&&user.plan&&!$('model').value)
  $('account').disabled=busy||loading||!loaded
  $('sample').disabled=busy||!loaded||!user.blender||loading
  for(const node of document.querySelectorAll('aside input,aside textarea,aside button:not(#run):not(#sample),aside select'))node.disabled=busy||loading
  $('review').disabled=busy||loading||mode==='direct'
  $('review').closest('.param').hidden=mode==='direct'
  $('effort').disabled=busy||loading||$('effort').options.length<2
  $('history').disabled=busy||loading
  $('cost').hidden=!result
  $('billing').innerHTML=user.plan?'使用ChatGPT订阅额度 · '+usage:'选定素材后，通过ChatGPT授权建模'
  $('count').textContent=$('note').value.length+' / 650'
  $('cropN').textContent=$('crop').value+'%'
  $('drop').hidden=!!source;$('picked').hidden=!source
  $('tabs').hidden=!!source&&!result
  $('metrics').hidden=!!source&&!result
  $('downloads').hidden=!result
  syncSave()
  $('mjPanel').hidden=!result
  if(!result)$('mjTab').hidden=true
  $('back').hidden=!source||!result
  $('title').textContent=result?'组织建模结果':source?'主视角预览':'腹腔镜局部组织'
  $('badge').textContent=result?($('badge').dataset.demo==='true'?'本地示例 · 已完成':'已完成'):source?'仅在本机':'示例工程'
  $('progress').hidden=!busy
}
function qualitySet(q){
  quality=q
  document.querySelectorAll('[data-val]').forEach(b=>b.classList.toggle('active',b.dataset.val===q))
}
$('quality').onclick=e=>{if(e.target.dataset.val)qualitySet(e.target.dataset.val)}
$('note').oninput=sync
function cropView(){
  $('cropN').textContent=$('crop').value+'%'
  if(!source||result)return
  const frame=source.frames[order[0]],s=$('stage')
  if(!frame)return
  let scale=Math.min(s.clientWidth/frame.width,s.clientHeight/frame.height)
  let margin=(s.clientHeight-frame.height*scale)/2
  $('photo').style.clipPath='inset(0 0 '+(margin+frame.height*scale*Number($('crop').value)/100)+'px 0)'
}
new ResizeObserver(cropView).observe($('stage'))
$('crop').oninput=cropView
function drawFrames(){
  result='';store.removeItem('job')
  $('frames').replaceChildren()
  const path='/api/input/'+source.tag+'/'
  source.frames.forEach(f=>{
    const tile=document.createElement('button')
    tile.title='设为主视角 · '+f.source
    tile.innerHTML='<img alt=""><span></span><input type="checkbox" class="mark" aria-label="纳入分析">'
    tile.firstChild.src=path+f.index
    tile.children[1].textContent=(order[0]===f.index?'主视 · ':'')+f.label
    tile.classList.toggle('chosen',order[0]===f.index)
    tile.lastChild.checked=order.includes(f.index)
    tile.onclick=e=>{
      if(e.target===tile.lastChild){
        if(!tile.lastChild.checked&&order.length===1){tile.lastChild.checked=true;toast('请至少保留一张图片。');return}
        if(tile.lastChild.checked&&order.length>=8){tile.lastChild.checked=false;toast('单次最多发送8帧，请先取消其他画面。');return}
        order=tile.lastChild.checked?[...order,f.index]:order.filter(i=>i!==f.index)
      }else order=[f.index,...order.filter(i=>i!==f.index)].slice(0,8)
      drawFrames()
    }
    $('frames').append(tile)
  })
  $('mainFile').textContent='主图来源 · '+source.frames[order[0]].source
  $('frameCount').textContent='已选 '+order.length+' / '+source.frames.length+' · 点击画面设为主视角'
  $('viewer').hidden=$('orbit').hidden=true;$('photo').hidden=false;$('photo').src=path+order[0]
  $('desc').textContent='首张主视图决定建模范围，勾选的其他画面用于判断厚度与遮挡。请移除可识别身份的信息。'
  sync();cropView()
}
async function upload(files){
  if(busy||loading||!files.length)return
  if(files.length>8||files.reduce((s,f)=>s+f.size,0)>250*1024**2)throw Error('请选择最多8个图片或视频文件，合计不超过250MB。')
  let data=new FormData();files.forEach(f=>data.append('media',f))
  loading=true;sync()
  $('runText').textContent='正在本机提取画面…'
  try{
    const next=await api('input',data)
    if(source){
      await api('input/'+source.tag+'/clear',{}).catch(()=>{})
      setFill(false)
    }
    source=next;order=initialFrames(source.frames);$('crop').value=0
    drawFrames()
  }finally{loading=false;sync()}
}
$('files').onchange=trap(async()=>{const files=[...$('files').files];$('files').value='';await upload(files)})
$('drop').onclick=$('replace').onclick=()=>$('files').click()
for(const k of ['dragover','drop','dragleave'])document.addEventListener(k,trap(async e=>{
  e.preventDefault();$('drop').classList.toggle('dragging',k==='dragover')
  if(k==='drop')await upload([...e.dataTransfer.files])
}))
function stats(m){
  $('parts').textContent=m.objects;$('faces').textContent=$('faces').dataset.original=Number(m.faces).toLocaleString('en-US');$('branches').textContent=m.branches
}
async function view(name){
  let current=++epoch
  $('outputType').textContent=name==='mujoco'?'.xml':'.blend'
  $('faces').textContent=name==='mujoco'?$('mjTab').dataset.faces:$('faces').dataset.original
  let prefix=result?'/api/jobs/'+result+'/':'/static/'
  document.querySelectorAll('[data-view]').forEach(b=>b.classList.toggle('active',b.dataset.view===name))
  $('photo').style.clipPath=''
  $('viewer').hidden=$('orbit').hidden=name!=='preview'
  $('photo').hidden=name==='preview'
  $('png').href=prefix+(name==='mujoco'?'mujoco/preview':name==='preview'?'front':name)+'.png'
  if(name!=='preview'){$('photo').src=$('png').href;return}
  try{load3D??=viewer($('viewer'));await load3D(prefix+'preview.bin')}
  catch(e){if(current===epoch){await view('clay');toast(e.message)}}
}
$('tabs').onclick=trap(async e=>{let b=e.target.closest('[data-view]');if(b)await view(b.dataset.view)})
$('full').onclick=trap(async()=>{if(document.fullscreenElement)await document.exitFullscreen();else await $('stage').requestFullscreen()})
$('reset').onclick=trap(async()=>{
  if(source)await api('input/'+source.tag+'/clear',{}).catch(()=>{})
  store.removeItem('form');store.removeItem('job');location.reload()
})
$('back').onclick=drawFrames
function preview(){
  result='';stats({objects:10,faces:2876916,branches:215})
  $('desc').textContent='按图像范围构建具有厚度的独立网格，支持在Blender中分层编辑。';sync();view('front')
}
async function track(tag){
  running=tag;store.setItem('job',tag)
  const t=Date.now()
  $('cancel').disabled=false
  try{
    while(true){
      let r=await api('jobs/'+tag)
      $('message').textContent=r.message
      $('meter').value=r.progress
      $('elapsed').textContent='已用时 '+Math.round((Date.now()-t)/1000)+' 秒'
      if(r.state==='done'){
        await displayResult(r);break
      }
      if(r.state!=='running'){
        store.removeItem('job')
        dialog(r.state==='cancelled'?'任务已取消':'未能完成建模','<p id="why"></p><p>'+usage+'</p>');$('why').textContent=r.message
        if(r.usage?.requests){let detail=document.createElement('p');detail.textContent=summaryUsage(r.usage);$('content').append(detail)}
        if(r.message.includes('登录'))action('重新登录',()=>login(user.profile),true)
        break
      }
      await new Promise(resolve=>setTimeout(resolve,1200))
    }
  }finally{busy=false;running='';sync()}
}
async function start(demo){
  if(busy)return
  const width=Number($('width').value)
  if(width<10||width>600)throw Error('主视野宽度应为10至600mm。')
  persist()
  busy=true;sync()
  if(matchMedia('(max-width:850px)').matches)$('stage').scrollIntoView({block:'center'})
  $('message').textContent='正在创建任务';$('meter').value=0
  try{
    const args={quality,width,demo,fillGaps:$('fillGaps').checked,vessels:$('vessels').checked}
    if(!demo)Object.assign(args,{mode,effort:$('effort').value,directConsent:mode==='direct',tag:source.tag,order,model:$('model').value,crop:Number($('crop').value),review:$('review').checked,note:$('note').value,consent:true})
    const job=await api('jobs',args)
    await track(job.tag)
  }finally{busy=false;sync()}
}
$('cancel').onclick=trap(async()=>{if(!running)return;await api('jobs/'+running+'/cancel',{});$('cancel').disabled=true;$('message').textContent='正在停止任务…'})
$('sample').onclick=()=>{
  dialog('在本机重建示例','<p>使用内置腹腔镜参数和当前网格精度运行Blender，生成可以下载的示例工程。不会使用上传素材或ChatGPT额度。</p>')
  action('运行本地示例',()=>start(true),true)
}
$('run').onclick=()=>{
  if(!source){$('files').click();return}
  if(!user.plan){account();return}
  dialog('确认发送范围','<p id="transfer"></p><p>仅提交你有权使用、已去除患者身份信息的图像。原始视频和音频留在本机。任务将使用你的ChatGPT订阅额度或积分。'+usage+'</p><label><input type="checkbox" id="approve">我确认上述素材已去标识化，并同意发送所选内容到OpenAI。</label>')
  $('transfer').textContent='确认后，全部原图和视频会按时间戳保存到本机asset目录。向OpenAI发送'+order.length+'张已选画面、建模要求及主视野宽度。'+(mode==='direct'?'直接建模需编写曲面代码、试渲染和对照修形，通常请求2次，若需修复最多3次，会使用更多时间和Token。':$('review').checked?'已启用校正，将再次发送所选画面、初步方案和试渲染图，共2次模型请求。':'本次共1次模型请求。')
  $('transfer').textContent+=$('fillGaps').checked?' 本机将尝试生成独立补形。':' 本次采用浮空建模，保留层间空隙。'
  const btn=action('确认并建模',()=>start(false),true)
  btn.disabled=true;$('approve').onchange=e=>btn.disabled=!e.target.checked
}
async function init(){
  $('run').disabled=$('sample').disabled=true
  user=await api('status');loaded=true
  $('engine').textContent=user.blender?'Blender已就绪':'未找到Blender'
  $('engine').classList.toggle('warn',!user.blender)
  $('account').textContent=user.signed?user.label:'Continue with ChatGPT'
  if(user.notice||store.getItem('logout'))toast(user.notice||store.getItem('logout'))
  store.removeItem('logout')
  $('modelRow').hidden=!user.plan
  if(user.plan) $('remaining').textContent='查询模型用量…'
  const state=JSON.parse(store.getItem('form')||'null')
  if(state){
    setMode(state.mode||'standard');preferred=state;qualitySet(state.quality)
    for(let k of ['note','width','crop'])$(k).value=state[k]
    $('review').checked=state.review;$('vessels').checked=state.vessels
    // Older sessions stored the old default as true, without a user opt-in.
    setFill(state.fillOptIn)
    if(state.source)source=await api('input/'+state.source).catch(()=>null)
    order=state.order
  }
  if(user.plan)models()
  let last=store.getItem('job')
  if(source)drawFrames();else preview()
  if(last){busy=true;sync();await track(last).catch(()=>{store.removeItem('job');busy=false;sync()})}
}


// Per-account options and usage. Unknown costs are never displayed as zero.
const format=n=>Number.isFinite(n)?n.toLocaleString('en-US'):'未返回'
const effortNames={none:'关闭',minimal:'最小',low:'低',medium:'中',high:'高',xhigh:'极高',max:'最大',ultra:'超高'}
const methods={standard:'参数建模',direct:'直接建模',legacy:'旧版工程',demo:'本地示例'}
function setMode(value){
  mode=value==='direct'?'direct':'standard'
  document.querySelectorAll('[data-method]').forEach(b=>{
    b.classList.toggle('active',b.dataset.method===mode);b.setAttribute('aria-pressed',String(b.dataset.method===mode))
  })
  $('costWarning').hidden=mode!=='direct'
  sync()
}
$('mode').onclick=e=>{if(e.target.dataset.method)setMode(e.target.dataset.method)}
function initialFrames(frames){
  const unique=new Set(),order=[]
  for(const f of frames)if(!unique.has(f.fileIndex)){order.push(f.index);unique.add(f.fileIndex)}
  for(const f of frames)if(order.length<8&&!order.includes(f.index))order.push(f.index)
  return order
}
function setEffort(value){
  const m=catalog.find(x=>x.id===$('model').value),levels=m?.efforts||[]
  const items=[new Option('模型默认'+(m?.default?' · '+(effortNames[m.default]||m.default):''),'')]
  levels.forEach(v=>items.push(new Option((effortNames[v]||v)+(effortNames[v]?' · '+v:''),v)))
  const initial=levels.includes('high')?'high':''
  $('effort').replaceChildren(...items)
  $('effort').value=value===''||levels.includes(value)?value:initial
  $('effortHint').textContent=levels.length?'':'账号未返回可选强度，将采用模型默认设置。'
  $('effort').disabled=busy||loading||!levels.length
  refreshRate().catch(()=>{})
}
$('model').onchange=()=>setEffort()
async function refreshRate(){
  clearTimeout(rateTimeout)
  rate=null
  const id=$('model').value
  $('remaining').textContent=user.plan?'剩余Token未返回':'登录后可查询用量'
  if(!id||!user.plan)return
  const data=await api('limits?model='+encodeURIComponent(id))
  if(id!==$('model').value)return
  rate=data.rate
  if(rate){
    $('remaining').textContent='限速窗口剩余 '+format(rate.remaining)+' Token'
    rateTimeout=setTimeout(()=>refreshRate().catch(()=>{}),Math.max(1000,rate.expires*1000-Date.now()+500))
  }
}
function summaryUsage(u){
  if(!u)return '此记录没有用量数据'
  if(u.total!=null)return '本次共 '+format(u.total)+' Token · '+u.requests+' 次请求'
  return u.known?'已报告 '+format(u.reported)+' Token · '+u.known+'/'+u.requests+' 次返回用量':'实际Token用量未返回'
}
function breakdown(u){
  dialog('本次Token消耗','<p id="useTotal"></p><div id="usageTable"></div><p>推理Token已包含在输出中，缓存Token已包含在输入中。缺失的数据不计为0。</p>'+usage)
  $('useTotal').textContent=summaryUsage(u)
  if(!u)return
  const table=document.createElement('table')
  function row(cells,tag='td'){
    const tr=document.createElement('tr')
    for(const v of cells){const el=document.createElement(tag);el.textContent=v;tr.append(el)}
    table.append(tr)
  }
  row(['请求','输入','输出','含推理','合计'],'th')
  for(const s of [...u.steps,{...u,phase:'总计'}])row([s.phase,format(s.input),format(s.output),format(s.reasoning),format(s.total)])
  $('usageTable').append(table)
  if(u.cached!=null)$('useTotal').textContent+='，其中缓存输入 '+format(u.cached)
}
$('costDetail').onclick=()=>breakdown(lastUsage)
$('quota').onclick=trap(async()=>{
  await refreshRate()
  dialog('用量与剩余Token','<p id="currentLimit"></p><p>限速窗口表示短时间内可用的请求量，不能当作ChatGPT订阅余额。登录接口没有提供精确的订阅剩余Token数，请在ChatGPT用量设置中查看账号和应用限额。</p>'+usage)
  $('currentLimit').textContent=rate?'当前模型最近一次返回的限速窗口剩余 '+format(rate.remaining)+' Token。记录时间 '+new Date(rate.observed*1000).toLocaleTimeString()+ (rate.reset?'，当时距重置约'+rate.reset+'。':'。'):'当前模型暂无有效的限速窗口数据。'
  if(lastUsage)action('查看当前结果的Token明细',()=>breakdown(lastUsage))
})
let saved=null, savingTag='', convertingTag='', conversionVersion=0
function syncSave(){
  const saving=!!result&&savingTag===result
  const waiting=!!result&&convertingTag===result
  $('saveModels').disabled=busy||loading||saving||waiting
  $('saveModels').querySelector('span').textContent=saving?'保存中…':'保存'
  $('saveModels').title=waiting?'请等待 MuJoCo 转换完成':'保存到本次建模的历史目录'
  $('saveInfo').hidden=!result||!saved
  if(!result||!saved)return
  const pending=!saved.mujoco&&!$('mjOpen').hidden
  $('savedLabel').textContent=(saved.mujoco?'已保存 Blender 和 MuJoCo':'已保存 Blender')+
    (pending?' · 再次保存可加入 MuJoCo':' · '+saved.savedAt.slice(11,19))
  $('savedPath').textContent='TissueLab/asset/'+result+'/'+saved.filename
}
$('saveModels').onclick=trap(async()=>{
  const tag=result
  savingTag=tag;syncSave()
  try{
    const data=await api('jobs/'+tag+'/save',{})
    if(result===tag)saved=data.saved
    toast('模型已保存到 TissueLab/asset/'+tag+'/')
  }finally{
    if(savingTag===tag)savingTag=''
    syncSave()
  }
})
$('showFolder').onclick=trap(()=>api('jobs/'+result+'/folder',{}))

async function refreshConversion(tag, start=false){
  const version=++conversionVersion, path='jobs/'+tag+'/mujoco'
  const active=()=>result===tag&&version===conversionVersion
  convertingTag=tag
  const button=$('mjConvert'), label=button.querySelector('span')
  button.hidden=false;button.disabled=true
  $('mjOpen').hidden=$('mjTab').hidden=$('mjDownload').hidden=$('mjProgress').hidden=true
  syncSave()
  $('mjTitle').textContent='MuJoCo 场景'
  $('mjStatus').textContent=start?'准备转换…':'检查本地场景…'
  label.textContent=start?'转换中…':'转换为 MuJoCo'
  try{
    let data=await api(path,start?{}:undefined)
    while(active()&&data.state==='running'){
      label.textContent='转换中…'
      $('mjStatus').textContent=data.message
      $('mjProgress').hidden=false;$('mjProgress').value=data.progress
      await new Promise(resolve=>setTimeout(resolve,750))
      if(!active())return
      data=await api(path)
    }
    if(!active())return
    $('mjProgress').hidden=true
    if(data.state==='error')throw Error(data.message)
    if(data.state==='done'){
      button.hidden=true
      $('mjTitle').textContent='MuJoCo 场景已就绪'
      $('mjStatus').textContent=data.meshes+' 个网格 · '+data.textures+' 张贴图 · 静态展示'
      $('mjDownload').href='/api/'+path+'/download.zip'
      $('mjDownload').title='场景、网格和贴图 · '+(data.size/1048576).toFixed(1)+' MB'
      $('mjDownload').hidden=$('mjOpen').hidden=false
      $('mjTab').dataset.faces=format(data.triangles)
      $('mjTab').hidden=!data.preview
      if(start&&data.preview)await view('mujoco')
    }else{
      $('mjStatus').textContent='保留组织颜色与纹理 · 静态展示'
      button.disabled=false
    }
  }catch(error){
    if(!active())return
    $('mjProgress').hidden=true
    label.textContent='重试转换';button.disabled=false
    $('mjStatus').textContent=error.message
  }finally{
    if(active()){convertingTag='';syncSave()}
  }
}
$('mjConvert').onclick=()=>refreshConversion(result,true)
$('mjOpen').onclick=trap(async()=>{
  $('mjOpen').disabled=true
  try{
    await api('jobs/'+result+'/mujoco/open',{})
    toast('正在本机打开 MuJoCo 窗口')
  }catch(error){
    await view('front')
    await refreshConversion(result)
    throw error
  }finally{$('mjOpen').disabled=false}
})
async function displayResult(r){
  result=r.tag;saved=r.saved;store.setItem('job',result)
  refreshConversion(result)
  $('badge').dataset.demo=String(r.demo)
  stats(r.metrics);$('desc').textContent=r.summary
  $('blend').href='/api/jobs/'+result+'/'+encodeURIComponent(r.filename);$('blend').download=r.filename
  $('blend').title=r.filename
  $('params').href='/api/jobs/'+result+'/plan.json'
  $('code').hidden=r.settings.mode!=='direct'
  $('code').href='/api/jobs/'+result+'/geometry.txt'
  lastUsage=r.usage
  $('spent').textContent=summaryUsage(lastUsage)
  $('spent').title=r.filename
  $('costDetail').hidden=!lastUsage
  sync()
  await view('front')
  refreshRate().catch(()=>{})
}
function el(tag,txt,cls){
  const node=document.createElement(tag);node.textContent=txt
  if(cls)node.className=cls
  return node
}
function renderHistory(){
  const word=$('findRecord').value.trim().toLowerCase()
  const visible=allRecords.filter(r=>[r.main,r.filename,r.created,r.settings.model,methods[r.settings.mode]].join(' ').toLowerCase().includes(word))
  $('historyInfo').textContent=visible.length+' 条记录 · '+(user.signed?'本机及当前连接':'登录后还可查看账号历史')
  $('records').replaceChildren()
  if(!visible.length)$('records').append(el('p',word?'没有匹配的记录。':'建模时自动归档，可在这里重新打开。'))
  for(const r of visible){
    const card=el('div','','historyCard'),desc=el('div','','historyText')
    const done=r.state==='done',base='/api/jobs/'+r.tag+'/'
    if(done){const img=el('img','');img.src=base+'front.png';img.loading='lazy';img.alt='';card.append(img)}
    else card.append(el('div',({error:'失败',cancelled:'已取消',running:'建模中',interrupted:'中断'})[r.state]||'未完成','historyBlank'))
    const fill=done?(r.metrics?.filled?' · 已补形':r.settings.fillGaps?' · 未生成补形':' · 浮空建模'):''
    desc.append(el('strong',r.filename),el('small',r.created.replace('T',' ').slice(0,19)+' · '+methods[r.settings.mode]+fill))
    desc.append(el('small',[r.settings.model,r.settings.effort?'推理 '+r.settings.effort:'',summaryUsage(r.usage)].filter(Boolean).join(' · ')))
    if(r.saved)desc.append(el('small',r.saved.mujoco?'已保存 Blender 和 MuJoCo':'已保存 Blender','savedMark'))
    if(!done)desc.append(el('small',r.message))
    const buttons=el('div','','historyButtons')
    if(done){
      const viewBtn=el('button','查看结果','link')
      viewBtn.onclick=trap(async()=>{
        const fresh=await api('jobs/'+r.tag)
        $('drawer').close()
        await displayResult(fresh)
        if(matchMedia('(max-width:850px)').matches)$('stage').scrollIntoView({block:'center'})
      })
      const dl=el('a','下载模型','link');dl.href=base+encodeURIComponent(r.filename);dl.download=r.filename
      buttons.append(viewBtn,dl)
      if(r.saved){
        const folder=el('button','打开文件夹','link')
        folder.onclick=trap(()=>api('jobs/'+r.tag+'/folder',{}))
        buttons.append(folder)
      }
    }
    if(r.canRestore){
      const restore=el('button','复用素材','link')
      restore.onclick=trap(async()=>{
        const restored=await api('history/'+r.tag+'/restore',{})
        const settings=restored.settings
        if(source)await api('input/'+source.tag+'/clear',{}).catch(()=>{})
        source=restored;order=settings.order
        for(const k of ['note','width','crop'])$(k).value=settings[k]??''
        for(const k of ['review','vessels'])$(k).checked=!!settings[k]
        setFill(false)
        qualitySet(settings.quality);setMode(settings.mode)
        if(catalog.some(m=>m.id===settings.model))$('model').value=settings.model
        else toast('原模型不可用，请重新确认当前模型。')
        setEffort(settings.effort)
        $('drawer').close();drawFrames();persist()
      })
      buttons.append(restore)
    }
    desc.append(buttons);card.append(desc);$('records').append(card)
  }
}
$('history').onclick=trap(async()=>{
  $('drawer').showModal()
  $('records').replaceChildren();$('findRecord').value='';$('historyInfo').textContent='正在读取本机记录…'
  try{allRecords=(await api('history')).records;renderHistory()}
  catch(e){$('historyInfo').textContent=e.message}
})
$('drawerClose').onclick=()=>$('drawer').close()
$('findRecord').oninput=renderHistory
trap(init)()

