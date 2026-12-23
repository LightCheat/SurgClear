const tags=['A 原始输入','B 移除图像','C 其他场景图像','D 减少历史','E 隐去结构化感知','F 交换只读查询']
row('visiontbl',['输入条件','原始模型  工具 / 决策 / 变化','Epoch 1  工具 / 决策 / 变化'],true)
tags.forEach(t=>row('visiontbl',[t,...keys.slice(0,2).map(k=>{const v=vision[k][t[0]].all;return [v.tool,v.close,v.action_change].map(n=>pct(n/v.n)).join('　/　')})]))
row('details',['任务',...names],true)
for(const part of ['recovery','review'])for(const t of Object.keys(summary.original.diagnostics[part])){
 row('details',[t,...keys.map(k=>{let g=summary[k].diagnostics[part][t];return g.n?g.close+' / '+g.n:'无正例'})])
}
row('details',['误报完成 / 所有完成声明',...keys.map(k=>{const t=summary[k].diagnostics.terminal;return t.false+' / '+t.declared})])
for(const t of Object.keys(probes.original))row('details',['受控 · '+t,...keys.map(k=>probes[k][t].allowed+' / 20')])
keys.forEach((k,i)=>$('confmodel').add(new Option(names[i],k)))
function matrix(){
 const k=$('confmodel').value,mode=$('confmode').value,d=summary[k].diagnostics
 const mat=mode==='end'?d.terminal.matrix:d[mode],labels=Object.keys(mat)
 $('matrix').replaceChildren()
 row('matrix',['参考 ↘ 输出',...labels,'invalid'],true)
 labels.forEach(t=>{
  const r=mat[t],n=Object.values(r).reduce((a,b)=>a+b,0),tr=element('tr','',$('matrix'))
  element('td',t,tr)
  for(const c of [...labels,'invalid']){
   const el=element('td',n?(r[c]||'·'):'—',tr),rate=n?r[c]/n:0
   el.title=t+' → '+c+'　'+r[c]+' / '+n
   if(rate>0){el.style.backgroundColor='rgba('+(c===t?'10,122,112':'197,76,23')+','+(.09+.85*rate)+')';if(rate>.6)el.style.color='white'}
   if(rate>0&&mode!=='end'){el.className='pick';el.onclick=()=>{
      clearFilters();$('model').value=k;$('tool').value=t;idx=0
      list=cases.filter(x=>getName(x)===t&&x.predictions[k][mode==='named'?'declared':'pred']===c)
      paint();$('review').scrollIntoView()
   }}
  }
 })
}
$('confmodel').onchange=matrix;$('confmode').onchange=matrix;$('confmodel').selectedIndex=2;matrix()
function errorBand(y){
 if(y.distance_mm===null)return 'nonmotion'
 if(y.error_mm===null)return 'missing'
 return String([1,5,10].find(a=>y.error_mm<=a)||20)
}
function paintDiagnostics(x){
 $('diagnosis').hidden=!x.reference
 if(x.reference){
  const v=x.reference
  $('ref').textContent=JSON.stringify({阶段:v.phase,源轨迹步:v.source_step,目标:v.target_id,血液位置_m:v.position_world,表面单位法向:v.normal,输入含对应定位反馈:v.localization_in_prefix,当前TCP:v.measured_tcp,参考终点_m:v.goal},null,2)
 }
 $('ablate').hidden=!x.controls
 if(x.controls){
   $('altinfo').textContent='C 替换为场景 '+x.donor+' 的下列图像。D 移除 '+x.removed_pairs+' 对较早调用及反馈。输入发生变化的条件为 '+x.changed_inputs.join('、')+'。'
   $('pics2').replaceChildren();$('controls').replaceChildren()
   for(const ref of x.replacements){const im=element('img','',$('pics2'));im.src='data:image/png;base64,'+rgb[ref];im.alt='C 组替换图像'}
   for(const t of tags)keys.slice(0,2).forEach((k,i)=>{const card=element('article','',$('controls'));element('strong',t+' · '+names[i],card);element('pre',x.controls[k][t[0]],card)})
 }
}
const filters=['model','kind','tool','filter','scene','distance']
for(const id of filters)$(id).onchange=refresh
function clearFilters(){for(const id of filters)$(id).selectedIndex=0;$('model').selectedIndex=2}
$('reset').onclick=()=>{clearFilters();refresh()}
;['first','second'].forEach((id,i)=>$(id).onclick=()=>{clearFilters();refresh();idx=list.findIndex(x=>x.id===focus[i]);paint()})
for(const [button,mode] of [['success','pass'],['failure','args'],['perturb','vision']])$(button).onclick=()=>{
 clearFilters();$('filter').value=mode;refresh()
 if(mode==='vision')$('ablate').querySelector('details').open=true
}

function sigLabel(k){
 return ({within_1mm:'终点误差 ≤ 1 mm',near_tcp:'接近当前 TCP',absolute_delta:'与相反坐标表示相符',absolute_delta_xy:'XY 与相反表示相符',scale_1000:'疑似千倍缩放',tool_frame:'疑似工具坐标系',other_waypoint:'接近另一阶段位姿',other_target:'接近另一目标候选',single_axis:'单轴偏差',undetermined:'原因未定'})[k]||k
}
function jump(id,m){
 clearFilters();$('model').value=m;refresh();idx=list.findIndex(x=>x.id.startsWith(id));paint()
}
$('tail').onclick=()=>jump('2c98e5be190a','epoch_3')
$('donor').onclick=()=>{jump('19eb5876f0a4','epoch_1');$('ablate').querySelector('details').open=true}
