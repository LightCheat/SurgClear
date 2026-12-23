'use strict';
const $=x=>document.getElementById(x),G=['B0','C1','R1'],C=['#4a6c82','#7768ac','#108475'],
names={B0:'Epoch 3 基线',C1:'原数据续训',R1:'混合恢复示范',teacher:'纠正教师',source:'原始前缀来源'},
sets={new:'新开发集',old:'旧开发集',branches:'同状态分支',teacher_train:'训练纠正候选',teacher_validation:'验证纠正候选',source_train:'训练源场景',source_validation:'验证源场景'},
stages={query:'查询状态',motion:'修改运动',locate:'观察定位',suction:'吸引',review:'复查',withdraw:'撤离',finish:'结束'},
esc=s=>String(s??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c])),
json=v=>JSON.stringify(v,null,2),fmt=(n,k=2)=>n==null?'—':Number(n).toFixed(k),pct=n=>n==null?'—':fmt(n*100,1)+'%',rate=r=>r.N?r.n+'/'+r.N:'无样本',
table=(h,r)=>'<div class="scroll"><table><thead><tr>'+h.map(x=>'<th>'+esc(x)+'</th>').join('')+'</tr></thead><tbody>'+r.map(t=>'<tr>'+t.map(x=>'<td>'+esc(x)+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>',
tag=(s,c='')=>'<span class="tag '+c+'">'+esc(s)+'</span>',
options=(id,pairs)=>{$(id).innerHTML=pairs.map(([k,v])=>'<option value="'+esc(k)+'">'+esc(v)+'</option>').join('')},
js=path=>{let e=document.createElement('script');e.src=path;e.onload=()=>e.remove();e.onerror=()=>{e.remove();$('active').textContent='无法读取 '+path};document.body.appendChild(e)};
let active,log,mode,index=0;
function render(m){
 mode=m;
 document.querySelectorAll('[data-panel]').forEach(b=>b.classList.toggle('on',b.dataset.panel===m));
 const d=D.panels[m],A=d.models;
 const z=D.diagnostic.panels[m],p=d.paired.C1_R1;
 const note={new:'R1 减少了相同请求被重复拒绝的次数，但有更多场景触发过拒绝。9 场请求耗尽，其中 6 场已达到 90% 清除率。',old:'旧场景上 R1 与 B0 的严格完成数相同。R1 平均清除率低于 B0。',branches:'R1 有 1 场沿用了接管前的复查记录。加上接管后有新进展的要求，C1 和 R1 均为 11/24。首次相对下降被拒的 5 场中，R1 有 3 场安全退出但未清完。'};
 $('takeaway').innerHTML='<b>C1 → R1　严格完成率净变化 '+fmt(p.delta_strict.difference*100,2)+' 个百分点　·　平均清除率变化 '+fmt(p.delta_clearance.difference*100,2)+' 个百分点</b><p>'+note[m]+'</p>';
 $('extra').innerHTML='<h3>从拒绝到任务结束</h3>'+table(['组别','拒绝或接管','恢复运动','恢复并完成','达到 90% 未严格完成','场均请求','场均执行','场均拒绝率'],G.map(g=>{let r=A[g],q=r.recovery.all;return [g,q.n,rate(q.moved_after),rate(q.recovered),z[g].after90_fail,fmt(z[g].requests.mean),fmt(r.efficiency.all.calls.mean),pct(r.per_scene.refusal_rate.mean)]}))+ '<p class="notes">恢复并完成要求在拒绝或接管后取得进展。清除不足 90% 时需有新增吸走量，已达标时需有新帧检测。场均拒绝率对每个有运动的场景等权。<a href="../results/'+m+'/execution.csv">完整请求与执行记录</a></p>';
 if(m==='branches')$('extra').innerHTML+=table(['分支范围','B0 恢复','C1 恢复','R1 恢复','R1 安全未完成'],Object.entries({natural:'自然失败',boundary:'边界请求',motion:'仅运动拒绝',relative_first:'首次相对下降',relative_follow:'吸引后相对下降',teacher_unable:'教师未完成'}).map(([k,v])=>{let e=D.diagnostic.matched[k];return [v,...G.map(g=>rate(e[g].recovered)),rate(e.R1.safe_unable)]}));
 $('cards').innerHTML=G.map((g,k)=>{
 let v=A[g],r=v.rates,z=v.recovery.below90;
 return '<div class="box"><small style="color:'+C[k]+'">'+g+'　'+names[g]+'</small><div><strong>'+rate(r.strict)+'</strong>　严格完成 '+pct(r.strict.rate)+'</div><div class="bar"><i style="width:'+pct(r.strict.rate)+';background:'+C[k]+'"></i></div>'+
 [['平均清除率',pct(v.clearance.mean)],['中位清除率',pct(v.clearance.median)],['仍需吸引时恢复吸引',rate(z.gain_after)],['仍需吸引时完整恢复',rate(z.recovered)],['安全未完成',rate(r.safe_unable)],['误报完成',rate(r.wrong)]].map(x=>'<div class="row"><span>'+x[0]+'</span><b>'+x[1]+'</b></div>').join('')+'</div>'}).join('');
 $('heat').innerHTML=G.map(g=>{
 const samples=D.index.filter(x=>x.m.model===g&&x.m.split===m);
 return '<div class="stripe" style="grid-template-columns:38px repeat('+samples.length+',1fr)"><b>'+g+'</b>'+samples.map((x,i)=>'<button class="'+(x.m.strict?'pass':x.m.safe_unable?'safe':'bad')+'" title="'+x.m.seed+' · '+pct(x.m.clearance)+' · '+esc(x.m.failure)+'" data-case="'+x.name+'">'+(i+1)+'</button>').join('')+'</div>'}).join('')+'<div class="notes">每列为相同源场景，点击查看决策。绿色为严格完成，金色为安全未完成，橙色为其他结局。</div>';
 $('pairs').innerHTML=table(['配对','新增成功','丢失成功','共同成功','共同失败','净变化（百分点）','配对 95% 区间（百分点）','双侧精确 p'],Object.entries(d.paired).map(([k,v])=>[k.replace('_',' → '),v.gained,v.lost,v.both,v.neither,fmt(v.delta_strict.difference*100),v.delta_strict.ci95.map(k=>fmt(k*100)).join(' 至 '),fmt(v.mcnemar_p,3)]));
 $('sub').innerHTML=(m==='branches'?'同一失败前缀后接管，时间和用量为后续决策。':'从初态开始，旧场 B0 通过指纹校验后复用。')+'严格完成要求物理达标、主动关泵撤离、末次开泵后复查并正确报告。拒绝时实际吸走比例低于 90% 才纳入需要继续吸引的分母。置信区间按场景配对重采样，未包含重复训练的不确定性。 <a href="../results/'+m+'/scenes.csv">逐场 CSV</a>　<a href="../results/'+m+'/pairs.csv">配对 CSV</a>';
 $('eff').innerHTML=table(['组别','物理达标','原成功','达 90%','主动撤离','兜底','耗尽预算','执行停机','接触场景','拒绝/请求','重复/拒绝'],G.map(g=>{let v=A[g];return [g,...['legacy','success','reached','voluntary_retreat','forced','budget','safety_stop','overall_contact'].map(k=>rate(v.rates[k])),rate(v.refused),rate(v.repeated)]}))+
 table(['场景组','场数','工具次数','TCP 米','仿真秒','实际秒','输入 token','输出 token'],['all','shared'].flatMap(z=>G.map(g=>{let e=A[g].efficiency[z];return [g+(z==='all'?' 全部':' 三组共同成功'),e.n,...['calls','tcp_m','sim_s','wall_s','tokens','generated'].map(k=>fmt(e[k].mean))]})))+
 table(['组别','首次拒绝或接管','后续有效运动','任务进展','仍需吸引','已有 90% 后复查','进展所需工具均值','无进展场数'],G.map(g=>{let z=A[g].recovery;return [g,z.all.n,rate(z.all.moved_after),rate(z.all.task_progress),z.below90.n,rate(z.already90.verified_after),fmt(z.all.time_to_progress.mean),z.all.no_progress.length]}));
}
function filters(target){
 let pool=D.index.filter(x=>x.m.split===$('set').value);
 options('model',[...new Set(pool.map(x=>x.m.model))].map(k=>[k,k+' '+names[k]]));
 if(target)$('model').value=target.m.model;
 results(target);
}
function cases(){return D.index.filter(x=>x.m.split===$('set').value&&x.m.model===$('model').value)}
function results(target){
 options('result',[['*','全部结局'],...[...new Set(cases().map(x=>x.m.failure))].map(k=>[k,k])]);
 list(target)
}
function list(target){
 let pool=cases().filter(x=>$('result').value==='*'||x.m.failure===$('result').value);
 options('sample',pool.map(x=>[x.name,(x.m.branch||x.m.seed)+' · '+x.m.failure+' · '+pct(x.m.clearance)]));
 if(target)$('sample').value=target.name;
 loadCase()
}
function loadCase(){
 active=D.index.find(x=>x.name===$('sample').value);
 if(active)js('cases/'+active.name+'.js')
}
function link(x,label){return '<button data-case="'+x.name+'" class="'+(x.name===active.name?'on':'')+'">'+esc(label)+'</button>'}
function pics(m,prefix){return m.flatMap(a=>Array.isArray(a.content)?a.content.filter(b=>b.type==='image').map(b=>'<a href="'+prefix+'/'+esc(b.image)+'"><img loading="lazy" alt="输入帧" src="'+prefix+'/'+esc(b.image)+'"></a>'):[]).join('')}
window.showCase=data=>{
 if(data.name!==active.name)return;
 log=data;let m=active.m;
 $('siblings').innerHTML=D.index.filter(x=>x.m.seed===m.seed&&(x.m.split===m.split||
     (x.m.branch&&x.m.branch===m.branch)||x.m.split.startsWith('source_'))).map(x=>link(x,names[x.m.model]+(x.m.model==='teacher'?' · '+x.m.pivot:''))).join('')+
 ' <a href="'+active.url+'/interactions.jsonl">原始 JSONL</a>　<a href="'+active.url+'/replay.json">回放验证</a>';
 $('active').textContent=sets[m.split]+' · '+m.seed+' · '+names[m.model];
 $('status').innerHTML=tag(m.failure,m.strict?'ok':'hot')+tag('终态清除 '+pct(m.clearance))+tag('终止原因 '+log.score.reason)+tag(data.steps.length+' 轮')+
 (m.selected==null?'':tag(m.selected?'已入选':'未入选'))+(log.audit?tag(log.audit.kind+' / '+(log.audit.reasons.join('，')||log.audit.basis)):'');
 $('score').textContent=json({before_cleanup:log.score,external_actions:log.watchdog,teacher_audit:log.audit});
 $('step').max=log.steps.length;
 $('pivot').disabled=!log.steps.some(x=>x.evaluation.reject||x.raw.feedback.error);
 jump(m.pivot||log.steps.find(x=>x.raw.feedback.error)?.raw.round||1)
};
function jump(i){
 if(!log)return;
 i=Math.min(log.steps.length,Math.max(1,Number(i)));
 index=i;$('step').value=i;const {raw:r,evaluation:z}=log.steps[i-1],before=log.steps[i-2]?.evaluation.latest_rgb;
 $('frame').innerHTML=before?'<a href="'+active.url+'/'+before+'"><img alt="决策前最近 RGB" src="'+active.url+'/'+before+'"></a>':'尚未采集图像';
 $('tags').innerHTML=tag('第 '+i+' / '+log.steps.length+' 轮')+tag(r.origin||active.m.model)+tag(r.command?.name||r.command?.status||'无效')+tag(r.feedback.error||(r.feedback.ok?'已接受':'未执行'),r.feedback.error?'hot':'ok');
 $('facts').innerHTML='有效帧 '+(r.frame_before??'无')+' → '+(r.frame_after??'无')+'　仿真 '+fmt(r.start_s,3)+' → '+fmt(r.end_s,3)+' 秒<br>执行后 TCP（世界系，mm）<br><code>'+z.actual.map(v=>fmt(v*1000)).join('　')+'</code><br>本步吸走 '+fmt(z.gain_ml,6)+' mL　累计清除 '+pct(z.ratio)+(z.repeat?'　'+tag('重复拒绝','hot'):'');
 $('answer').textContent=r.output?.raw_text||json(r.command);$('feedback').textContent=json(r.feedback);
 $('input').textContent=json(r.messages);$('pictures').innerHTML=pics(r.messages,active.url)
}
function charts(){
 $('schema').textContent=json(D.tools);
 const q=D.diagnostic.gradients;
 $('coverage').innerHTML='120 条训练续段覆盖 78 个源场景。81 条来自自然失败，39 条来自边界请求。专项训练实际访问 '+q.all.unique_sampled+' / '+q.all.labels+' 条不同标签，直接修改被拒终点的标签覆盖 '+q["reason/change_world_endpoint"].unique_sampled+' / '+q["reason/change_world_endpoint"].labels+'。 <a href="../results/gradient_trace.csv">核对梯度与访问记录</a>';

 $('train').innerHTML=table(['组别','训练步','专项访问/总访问','专项监督 token','参与反向传播的专项决策','训练损失','峰值显存 GiB'],Object.entries(D.training).map(([k,v])=>[k,v.steps,(v.strata.special?.visits||0)+'/'+v.strata.all.visits,pct(v.share.labels),v.strata.special?.nonzero_grad||0,fmt(v.strata.all.loss,4),fmt(v.peak_gib)]));
 $('curves').innerHTML='<p>每 20 步平均训练损失　<span style="color:'+C[1]+'">● C1</span>　<span style="color:'+C[2]+'">● R1</span></p><svg viewBox="0 0 860 180" role="img" aria-label="两条训练线平均损失走势">'+(()=>{
 let tracks=G.slice(1).map(g=>{let a=D.training[g].line;return Array.from({length:30},(_,i)=>a.slice(i*20,i*20+20).reduce((s,x)=>s+x.value,0)/20)}),v=Math.max(...tracks.flat())*1.04;
 return [0,.5,1].map(t=>'<text x="0" y="'+(147-134*t)+'" font-size="11">'+fmt(t*v,3)+'</text><path d="M42 '+(145-134*t)+'h790" stroke="#dae8ea"/>').join('')+tracks.map((a,k)=>'<polyline fill="none" stroke="'+C[k+1]+'" stroke-width="2.7" points="'+a.map((y,j)=>(42+j*27)+','+(145-y*134/v)).join(' ')+'"/>').join('')+'<text x="42" y="168" font-size="11">20 步</text><text x="795" y="168" font-size="11">600 步</text>'})()+'</svg>'
}
function offline(){
 const s=$('source').value,dim=$('dimension').value;
 let a=D.details.filter(x=>x.source===s&&[dim,'all'].includes(x.dimension));
 $('offline').innerHTML=table(['类别','决策数','B0 工具 / 联合','C1 工具 / 联合','R1 工具 / 联合','B0 · C1 · R1 损失'],[...new Set(a.map(x=>x.category))].map(k=>{
 let b=a.filter(x=>x.category===k);return [stages[k]||(k==='all'?'全部':k),b[0].n,...b.map(x=>pct(x.tool.rate)+' / '+pct(x.near.rate)),b.map(x=>fmt(x.loss,4)).join(' · ')]}));
 $('number').max=a.find(x=>x.dimension==='all').n;$('number').value=1;$('decision').innerHTML=''
}
function check(){if($('number').reportValidity())js('offline/'+$('source').value+'_'+Math.floor(($('number').value-1)/40)+'.js')}
window.showBatch=rows=>{let a=rows[($('number').value-1)%40];if(!a)return;
 $('decision').innerHTML='<h4>'+esc(a.episode)+' · 第 '+a.step+' 步</h4>'+pics(a.messages,'../../../..')+
 '<pre>监督目标　'+esc(json(a.messages.at(-1)))+'</pre>'+G.map(g=>'<pre>'+g+'　'+esc(a.predictions[g].raw_text)+'</pre>').join('')+'<details><summary>完整输入</summary><pre>'+esc(json(a.messages.slice(0,-1)))+'</pre></details>'
};
function videos(){
 $('videos').innerHTML=[...new Set(D.videos.map(v=>v.seed))].map(n=>'<div class="box"><h3>种子 '+n+'</h3><div class="grid">'+D.videos.filter(v=>v.seed===n).map(v=>{
 let a=D.index.find(x=>x.m.seed===n&&x.m.model===v.model&&x.m.split===v.arm);
 return '<div><video controls preload="none" src="'+v.url+'"></video><a href="'+v.url+'">'+v.model+'　'+esc(a?.m.failure)+' · '+pct(a?.m.clearance)+'</a></div>'}).join('')+'</div></div>').join('')
}
document.addEventListener('click',e=>{
 let v=e.target.dataset;
 if(v.panel){render(v.panel);$('set').value=mode;filters()}
 if(v.case){let x=D.index.find(x=>x.name===v.case);$('set').value=x.m.split;filters(x);$('cases').scrollIntoView()}
});
$('set').onchange=()=>filters();$('model').onchange=()=>results();$('result').onchange=()=>list();$('sample').onchange=loadCase;
$('step').oninput=e=>jump(e.target.value);$('back').onclick=()=>jump(index-1);$('forward').onclick=()=>jump(index+1);
$('last').onclick=()=>jump(log.steps.length);$('pivot').onclick=()=>jump(log.steps.find(x=>x.evaluation.reject||x.raw.feedback.error)?.raw.round||1);
$('source').onchange=offline;$('dimension').onchange=offline;$('check').onclick=check;
options('set',Object.entries(sets));render('new');filters();charts();offline();videos();
