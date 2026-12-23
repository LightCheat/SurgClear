'use strict';
const $=id=>document.getElementById(id), D=JSON.parse($('data').textContent), R=D.results;
const arms=['A','F','T','FT'], full={A:'基线',F:'拒绝反馈',T:'任务说明',FT:'反馈与说明',B:'拒绝反馈副本'};
const kinds={single:'单池',double:'双池',triple:'三池',residual:'残血',edge:'边缘',contrast:'大小池'};
const seeds=Object.keys(D.kinds).sort().map(Number),num=(n,d=2)=>n==null?'—':Number(n).toFixed(d),pc=(n,d=1)=>n==null?'—':num(n*100,d)+'%',signed=(n,d=1)=>(n>0?'+':'')+num(n,d);
const set=(id,t)=>$(id).innerHTML=t,txt=(id,t)=>$(id).textContent=t,esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'})[c]);
const title=m=>m==='epoch_2'?'Epoch 2':'Epoch 3', fmt=x=>esc(JSON.stringify(x,null,2));
let model='epoch_2', left=null,right=null,busy=0,cursor=1;
const ratio=(x,n)=>n?x+'/'+n:'—',badge=x=>x.strict?'good':x.legacy?'warn':'bad',mark=x=>x.strict?'✓':x.legacy?'△':'×';
const group=(g,a)=>R.groups[g][a].all,rec=(g,a,s)=>D.stats.find(x=>x.model===g&&x.arm===a&&x.seed==s);
const tables=(h,body)=>'<table><thead><tr>'+h.map(x=>'<th>'+x+'</th>').join('')+'</tr></thead><tbody>'+body.map(r=>'<tr'+(String(r[0]).startsWith('FT')?' class=pick':'')+'>'+r.map(c=>'<td>'+c+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
const card=(cap,v,hint)=>'<div class=box><small>'+cap+'</small><b>'+v+'</b><small>'+hint+'</small></div>';
const change=(v,sign=1)=>'<span class="'+(v*sign>0?'up':v?'down':'')+'">'+signed(v,0)+'</span>';
const interval=(t,s=100)=>signed(t.mean*s)+' ['+t.ci.map(x=>num(x*s,1)).join(', ')+']';
function switchEpoch(g){
 model=g;
 $('e2').classList.toggle('on',g==='epoch_2');$('e3').classList.toggle('on',g==='epoch_3');$('epoch').value=g;
 const A=group(g,'A'), FT=group(g,'FT'), P=R.paired[g], best=arms.slice().sort((a,b)=>group(g,b).strict-group(g,a).strict)[0], top=group(g,best);
 set('metrics',card(title(g)+' · 基线严格完成',A.strict+'/20','物理达标 '+A.legacy+' 场')+card('本批最高严格完成 · '+best,top.strict+'/20','相对 A '+signed(top.strict-A.strict,0)+' 场')+card('FT · 平均清除率',pc(FT.clearance.mean,2),'中位数 '+pc(FT.clearance.median,2))+card('FT · 无进展重复拒绝',FT.repeats+' 次','基线 '+A.repeats+' 次'));
 set('overview',tables(['组别','≥90%','原口径','严格完成','新增 / 丢失','平均清除率','误报 / 声明','主动失败退出','外部兜底','重复拒绝','比 A'],arms.map(a=>{
 let x=group(g,a);return [a+' · '+full[a],x.reached,x.legacy,x.strict+'/20',a==='A'?'—':P[a].strict.added.length+' / '+P[a].strict.lost.length,'<span class=tick><i style="width:'+pc(x.clearance.mean)+'"></i></span>'+pc(x.clearance.mean,2),ratio(x.wrong,x.claim),x.unable,x.forced,x.repeats,a==='A'?'—':change(x.repeats-A.repeats,-1)]})));
 txt('conclusion',title(g)+' 中，'+best+' 的严格完成数最高，较基线多 '+(top.strict-A.strict)+' 场。三种干预的重复拒绝总数都高于 A。重复停机减少和重复请求减少是两个不同的指标。');
 set('recovery',tables(['组别','拒绝次数','受保护','恢复运动','恢复吸入','成功','停机 / 碰撞'],arms.map(a=>{let x=group(g,a);return[a,x.rejects,x.protected+'/20',ratio(x.restored_move,x.protected),ratio(x.restored_gain,x.protected),ratio(x.protected_success,x.protected),x.safety_stop+' / '+x.collision]})));
 set('post',tables(['组别','达标中成功','后续下降','再被拒','再次吸入','吸入 mL'],arms.map(a=>{let x=group(g,a);return[a,ratio(x.success,x.reached),x.post_down,x.post_rejected,x.post_gains,num(x.post_ml,4)]})));
 set('transitions',tables(['对照','共同成功','共同失败','新增种子','丢失种子','严格完成差 [95% 区间]','双侧 p'],arms.slice(1).map(a=>{let x=P[a].strict;const links=l=>l.map(n=>'<button data-compare="'+a+'" data-seed="'+n+'">'+n+'</button>').join(' ')||'—';return[a+' − A',x.both.length,x.neither.length,links(x.added),links(x.lost),interval(P[a].effects.strict),num(x.p,3)]})));
 const keys={F_main:'F 主效应',T_main:'T 主效应',interaction:'交互效应',FT_vs_A:'FT − A'};
 set('factors',tables(['比较','严格完成差','平均清除率差','每场重复次数差','每场保护拒绝差'],Object.entries(keys).map(([k,v])=>{let r=R.effects[g][k];return [v,interval(r.strict),interval(r.clearance),interval(r.repeats,1),interval(r.rejects,1)]})));
 set('token',tables(['组别','F 生效轮次','平均 F 增量','干预总增量','裁剪后净增量','发生额外裁剪的轮次','额外裁掉图片'],arms.map(a=>{let x=group(g,a);return[a,x.affected_rounds,x.affected_rounds?num(x.feedback_tokens/x.affected_rounds,1):'—',x.extra_tokens,x.net_tokens,x.clipped_rounds,x.lost_images]})));
 efficiency();grid();
 let e=[];
 for(let a of ['FT','F','T'])for(let id of ['added','lost']){let n=P[a].strict[id][0];if(n)e.push('<button data-compare="'+a+'" data-seed="'+n+'">'+a+(id==='added'?' 新增':' 丢失')+' · '+n+'</button>')}
 set('examples',e.join(''));
}
function efficiency(){
 set('efficiency',tables(['方法','场景','工具数','推理轮数','输入 Token','输出 Token','TCP m','仿真 s','墙钟 s'],arms.map(a=>{
 let p=$('subset').value==='common'?R.common_efficiency[model][a]:group(model,a).efficiency;
 return[a,p.calls.n,...['calls','rounds','tokens','generated','tcp_m','sim_s','wall_s'].map(k=>num(p[k].mean,['tokens','generated'].includes(k)?0:2))]})));
}
function grid(){
 let f=$('filter').value;
 let list=seeds.filter(n=>{let a=rec(model,'A',n);return f==='all'||(f==='diff'&&arms.some(b=>rec(model,b,n).strict!==a.strict))||(f==='guard'&&a.protected)||(f==='miss'&&!a.strict)});
 set('grid',tables(['种子','类型',...arms.map(k=>k+' · '+full[k])],list.map(n=>[n,kinds[D.kinds[n]],...arms.map(a=>{let x=rec(model,a,n);return '<button class="'+badge(x)+'" data-seed="'+n+'" data-compare="'+(a==='A'?'FT':a)+'">'+mark(x)+' '+pc(x.clearance)+' · '+x.repeats+' 次</button>'})])));
}
function forks(){
 let d=R.branches;
 let lines=[['首次拒绝后前 6 轮再提相同位姿','first6_same'],['前 6 轮恢复运动','first6_move'],['前 6 轮恢复吸入','first6_gain'],['全程恢复运动','move'],['全程恢复吸入','gain'],['主动撤离并保持','voluntary_return'],['严格完成','strict'],['全程重复次数','repeats']];
 set('forktable',tables(['分支',...lines.map(a=>a[0])],['A','B'].map(a=>[a,...lines.map(([k,f])=>f==='repeats'?d[a][f]:ratio(d[a][f],d.n))])));
 set('forkbuttons',D.forks.filter(x=>x.arm==='B').map(x=>'<button class="'+badge(x)+'" data-compare=B data-seed="'+x.seed+'">'+x.seed+'</button>').join(''));
 set('labels',tables(['数据','恢复标签','只读状态','修改运动','感知复查','恢复分支的完整结束标签'],Object.entries(D.audit).map(([k,v])=>[k==='train'?'训练':'验证',v.recovery_labels,v.types.status_read,v.types.changed_move,v.types.perception,v.complete_exit])));
 set('dry',tables(['无效吸引场景','实际持续 s','最近历史点 mm','与吸口轴夹角','最近液格 mm'],D.diagnosis.ineffective.map(x=>[x.seed,num(x.duration_s,3),num(x.distance_mm),num(x.angle_deg)+'°',num(x.minimum_liquid_mm)])));
}
const cache=new Map();
window.registerTrace=(id,steps)=>cache.set(id,steps);
function read(x){
 return new Promise((resolve,reject)=>{
 if(cache.has(x.key)){resolve(cache.get(x.key));return}
 const script=document.createElement('script');script.src='traces/'+x.key+'.js';
 script.onload=()=>{script.remove();cache.has(x.key)?resolve(cache.get(x.key)):reject(Error(x.key))};
 script.onerror=()=>reject(Error(x.key));document.head.appendChild(script);
 });
}
async function compare(g,arm,seed,jump=false){
 const id=++busy;
 if(arm==='B'){g='epoch_2';if(!D.forks.some(x=>x.seed==seed))seed=D.forks[0].seed}
 if(model!==g)switchEpoch(g);
 $('arm').value=arm;$('case').value=seed;
 let pick=a=>arm==='B'?D.forks.find(x=>x.arm===a&&x.seed==seed):rec(g,a,seed);
 let a=pick('A'),b=pick(arm);txt('where',title(g)+' · '+seed+' · '+(arm==='B'?'分支':'主实验'));
 if(jump)$('evidence').scrollIntoView();
 try{
 let [u,v]=await Promise.all([read(a),read(b)]);if(id!==busy)return;
 left={r:a,d:u};right={r:b,d:v};$('position').max=Math.max(u.length,v.length);
 const start=b.first_key||b.first_exact||a.fork+1||a.first||1;
 txt('diff',(a.fork?'共同重放至第 '+a.fork+' 轮，后续重新推理。':'')+'首次参数差异 '+(b.first_exact||'无')+'，关键行为分歧 '+(b.first_key||'无')+'。关键行为按工具、执行状态、非运动参数或超容差位姿区分。');
 seek(start);$('evidence').dataset.loaded=b.key;
 }catch(e){txt('diff','轨迹文件未能加载，请保留报告旁的 traces 目录。'+e.message)}
}
function lane(x,j){
 const r=x.r,d=x.d, a=d[j-1];
 const heading='<div class="row spread"><b>'+r.arm+' · '+full[r.arm]+'</b><span class="tag '+badge(r)+'">'+mark(r)+' '+pc(r.clearance,2)+' · '+(r.strict?'严格完成':r.legacy?'仅物理达标':'未达标')+'</span></div><p class=muted>终局 '+esc(r.end)+'　'+(r.off?'泵已关闭':'泵仍开启')+'　'+(r.home?'已达到撤离高度':'未达到撤离高度')+'　'+(r.forced?'外部清理':'无外部清理')+'</p>';
 const track='<div class=track>'+d.map((q,i)=>'<button title="'+(i+1)+' '+esc(q.cmd?.name||q.cmd?.status||'invalid')+'" data-round="'+(i+1)+'" class="'+(q.feedback.error?'r':q.gain>1e-10?'g':q.cmd?.name?.startsWith?.('move')?'m':'')+(j===i+1?' now':'')+'"></button>').join('')+'</div>';
 if(!a)return heading+track+'<p>本轨迹已于第 '+d.length+' 轮结束。</p>';
 const img=p=>'<a href="'+r.base+'/'+p+'" target="_blank" rel="noopener"><img alt="实际相机观测" src="'+r.base+'/'+p+'"></a>';
 const stamp=a.frame?'有效帧 '+a.frame:a.latest?'历史图片 · 当前已失效':'尚未取图';
 const xyz=p=>p.position_m.map(x=>num(x*1000,3)).join('　');
 const files=['interactions.jsonl','score.json','cleanup.json','replay.json'];
 return heading+track+'<div class="row spread"><span class=tag>'+esc(a.cmd?.name||a.cmd?.status||'格式无效')+'</span><span class=muted>'+stamp+' · '+num(a.seconds,3)+' s</span></div>'+
 '<div class=scene>'+(a.latest?img(a.latest):'本轮结束时还没有相机图像')+'</div>'+
 '<div class=strip><small>本轮输入图</small>'+(a.images.map(img).join('')||'<small>无</small>')+'</div>'+
 '<h3>模型原始动作'+(a.prefix?' · 重放前缀':'')+'</h3><pre class=raw>'+esc(a.output)+'</pre>'+
 '<div class="row spread"><h3>公开反馈</h3><span class="tag '+(a.feedback.error?'bad':'good')+'">'+esc(a.feedback.error||a.feedback.code||'正常')+'</span></div>'+
 '<pre class=result>'+fmt(a.feedback)+'</pre><small>实测 TCP 世界坐标 · 毫米</small><pre>调用前　'+xyz(a.before)+'\n调用后　'+xyz(a.after)+'</pre>'+
 '<p class=muted>事后评价　本轮推进 '+num(a.dt,3)+' 秒，吸入 '+num(a.gain,6)+' mL。</p>'+
 (a.audit?.feedback?'<h3>送入上下文的 F 记录</h3><pre class=fmsg>'+esc(a.audit.feedback)+'</pre>':'')+
 '<details class=context><summary>本轮模型实际上下文 · '+a.tokens+' Token</summary><pre>'+fmt(a.input)+'</pre></details>'+
 '<details><summary>位姿和上下文裁剪记录</summary><pre>'+fmt({before:a.before,after:a.after,audit:a.audit})+'</pre></details>'+
 '<div class=links>'+files.map(k=>'<a href="'+r.base+'/'+k+'">'+k+'</a>').join('')+'</div>';
}
function seek(j){
 if(!left)return;cursor=Math.min(Math.max(1,j),+$('position').max);$('position').value=cursor;txt('step','第 '+cursor+' 轮 / '+$('position').max);
 $('prev').disabled=cursor===1;$('next').disabled=cursor===+$('position').max;
 set('left',lane(left,cursor));set('right',lane(right,cursor));
}
$('case').innerHTML=seeds.map(n=>'<option value="'+n+'">'+n+' · '+kinds[D.kinds[n]]+'</option>').join('');
$('e2').onclick=()=>compare('epoch_2','FT',12444201);$('e3').onclick=()=>compare('epoch_3','T',12444200);
$('epoch').onchange=()=>compare($('epoch').value,$('arm').value==='B'?'FT':$('arm').value,$('case').value);
$('case').onchange=$('arm').onchange=()=>compare(model,$('arm').value,$('case').value);
$('subset').onchange=efficiency;$('filter').onchange=grid;
$('prev').onclick=()=>seek(cursor-1);$('next').onclick=()=>seek(cursor+1);$('position').oninput=()=>seek(+$('position').value);
$('first').onclick=()=>seek(right.r.first_key||right.r.first_exact||1);
$('exact').onclick=()=>seek(right.r.first_exact||1);
$('protected').onclick=()=>seek(left.r.fork||left.r.first||right.r.first||1);
document.addEventListener('click',e=>{let b=e.target.closest('[data-compare],[data-round]');if(!b)return;
if(b.dataset.compare)compare(model,b.dataset.compare,+b.dataset.seed,true);else seek(+b.dataset.round)});
forks();switchEpoch('epoch_2');compare(model,'FT',12444201);txt('footer','Surgical RUA · Phase 12.5　/　冻结指纹 '+R.freeze);

