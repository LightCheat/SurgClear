"use strict";
const $=id=>document.getElementById(id);
const esc=x=>String(x??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const D=window.RESULTS,rows=D.rows,groups=["A","D","D1","D2"];
const titles={A:"原始基线",D:"进展记忆",D1:"加入拒绝与定位记录",D2:"再加收尾证据"};
const categories={single:"单池",double:"双池",triple:"三池",contrast:"大小对照",edge:"边缘",residual:"残留"};
const causes={request_limit:"请求耗尽",round_limit:"轮数耗尽",time_limit:"仿真超时",repeated_without_change:"原地循环",invalid_decisions:"连续无效",model_completed:"声明完成",model_unable:"主动退出",safety_stop:"执行保护"};
const outcomes={both:"共同完成",neither:"共同未完成",gained:"新增成功",lost:"丢失成功"};
const labels={branch:"历史分支",fresh:"全新初态"};
const num=(x,d=2)=>Number.isFinite(x)?x.toFixed(d):"—";
const pct=(x,d=2)=>Number.isFinite(x)?num(100*x,d)+"%":"—";
const delta=(x,d=2)=>Number.isFinite(x)?(x>0?"+":"")+num(x,d):"—";
const json=x=>esc(JSON.stringify(x,null,2));
const detail=(title,body)=>'<details><summary>'+esc(title)+'</summary>'+body+'</details>';
const dataBlock=(name,obj)=>detail(name,'<pre>'+json(obj)+'</pre>');
const badge=g=>'<span class="arm '+g+'">'+g+'</span>';
const arr=(rr,k)=>rr.map(r=>r[k]).filter(x=>x!=null);
const sum=(rr,k)=>arr(rr,k).reduce((a,b)=>a+Number(b),0);
const avg=(rr,k)=>arr(rr,k).length?sum(rr,k)/arr(rr,k).length:null;
const unique=xs=>[...new Set(xs)];
const link=(path,name)=>'<a href="'+esc(path)+'" rel="noopener" target="_blank">'+esc(name)+' ↗</a>';
const tr=(cells,tag="td")=>'<tr>'+cells.map(v=>'<'+tag+'>'+v+'</'+tag+'>').join("")+'</tr>';
const table=(head,body)=>'<table><thead>'+tr(head,"th")+'</thead><tbody>'+body.join("")+'</tbody></table>';
const opt=(val,t)=>'<option value="'+esc(val)+'">'+esc(t)+'</option>';
const grouped=(st,g)=>rows.filter(r=>r.stage===st&&(!g||g===r.group));
const forSeed=(st,n)=>grouped(st).filter(r=>r.seed===n).sort((a,b)=>groups.indexOf(a.group)-groups.indexOf(b.group));
const seeds=st=>unique(grouped(st).map(r=>r.seed)).sort((a,b)=>a-b);
const arms=st=>groups.filter(g=>grouped(st,g).length);
const outcome=(a,b)=>a&&b?(a.strict?(b.strict?"both":"lost"):(b.strict?"gained":"neither")):"single";
const stopName=r=>r.strict?"严格完成":r.wrong?"误报完成":r.evidence_gap?"缺证完成":r.safe_unable?"安全退出":(causes[r.reason]||esc(r.reason));
const status=r=>'<span class="'+(r.strict?"pass":"fail")+'">'+stopName(r)+'</span>';
const warn=m=>{$("error").hidden=false;$("error").textContent=m;};
let stage=grouped("fresh").length?"fresh":"branch",pair="",current=null,round=1,traces=[],nonce=0,target=null;
function overview(){
  const fresh=grouped("fresh"),winner=D.selection?.winner;
  const rec=typeof D.recommendation==="string"?D.recommendation:"";
  const freshDone=seeds("fresh").length===12&&["A","D",winner].filter(Boolean).every(g=>grouped("fresh",g).length===12);
  const selected=winner?"历史筛选入围 "+winner+"。":D.selection?"历史筛选没有入围配置。":"历史分支用于筛选。";
  $("lead").textContent=selected+(freshDone&&rec?"本次开发筛查建议优先考虑 "+rec+"。":"新场单独检验配置差异。")+"两批分开统计，保留全部策略失败记录。";
  $("highlights").innerHTML=[
    ["历史接管点",seeds("branch").length+" / 16"],["新场初态",seeds("fresh").length+" / 12"],
    ["实际新后缀",grouped("branch").filter(r=>r.group!=="D").length+" 条"],
    ["新场闭环",fresh.length+" 条"]
  ].map(([title,val])=>'<div>'+esc(title)+'<strong>'+esc(val)+'</strong></div>').join("");
  $("run").textContent=D.run;
  const elapsed=D.runtime?.elapsed_s;
  if(Number.isFinite(elapsed))$("duration").innerHTML='<p>从任务启动至队列结束 '+num(elapsed/3600,2)+' 小时，含独立回放与核验。分支和新场计时见时间线记录。</p>';
  $("selection").textContent=JSON.stringify(D.selection||"尚未完成筛选",null,2);
  $("files").innerHTML=Object.entries(D.sources).map(([n,p])=>link(p,n)).join("");
  archive();
}
function loadStage(st,preference){
  stage=st;
  const branch=stage==="branch";
  for(const id of ["stage","batch"]){
    $(id).innerHTML=Object.entries(labels).map(([k,v])=>'<button data-stage="'+k+'" class="'+(k===stage?"active":"")+'" '+(grouped(k).length?"":"disabled")+'>'+v+'</button>').join("");
  }
  const opts=Object.keys(D.comparisons?.[stage]||{}).filter(k=>k.includes("-"));
  pair=opts.includes(preference)?preference:(opts[0]||arms(st)[0]||"");
  for(const id of ["pair","compare"]){
    $(id).innerHTML=(opts.length?opts:arms(st)).map(k=>opt(k,k.replace("-"," − "))).join("");
    $(id).value=pair;
  }
  $("basis").textContent=branch?"仅统计历史 D 实际触发的接管点。D 复用原后缀，D1、D2 从第 k+1 轮分别生成，保留原预算与全部已取得的证据。":"每组均由初始时刻独立生成，未触发场景也计入。触发列是同一 R/L 规则在各自轨迹上的离线识别数。";
  $("scope").textContent=(branch?"轮数与耗时只计后缀，历史计时可能漂移。":"全场计时不含独立回放。")+" 误报表示受理完成但物理未达标。缺证完成表示物理达标且报告完成，但缺少严格要求的主动证据。";
  $("costLabel").textContent=branch?"后缀均轮数":"场均轮数";
  $("timeLabel").textContent=branch?"后缀推理均秒":"场均秒";
  $("overviewRows").innerHTML=arms(st).map(g=>{
    const r=grouped(st,g),n=r.length,w=sum(r,"strict");
    return tr([badge(g)+titles[g],'<b>'+w+' / '+n+'</b><small>'+pct(w/n,1)+'</small><div class="bar"><b style="width:'+pct(w/n)+'"></b></div>',
      pct(avg(r,"clearance")),r.filter(x=>x.trigger_k).length,sum(r,"review"),sum(r,"wrong")+" / "+sum(r,"claim"),sum(r,"evidence_gap"),sum(r,"request_limit"),
      num(avg(r,branch?"suffix_rounds":"rounds"),1),num(avg(r,branch?"suffix_inference_s":"total_wall_s"),1)]);
  }).join("");
  $("matrix").innerHTML='<div class="tiles">'+seeds(st).map(n=>'<button data-seed="'+n+'">'+n+
    '<div class="tilemarks">'+forSeed(st,n).map(r=>'<i class="'+(r.strict?"ok":"")+'" title="'+stopName(r)+'">'+r.group+(r.strict?" ✓":" ×")+'</i>').join("")+'</div></button>').join("")+'</div>'+
    '<p class="sub">✓ 严格完成　× 未严格完成　选择场景进入同步回放</p>';
  comparison();cases();recovery();
}
function ciPlot(stats){
  const items=[["严格完成率",stats.delta_strict],["平均清除率",stats.delta_clearance]];
  const x=x=>278+x*146;
  return '<svg class="plot" viewBox="0 0 540 148" role="img" aria-label="严格完成和清除率的配对差值区间">'+
    '<g font-size="12" fill="#586e77" text-anchor="middle">'+[-1,-.5,0,.5,1].map(a=>
      '<text x="'+x(a)+'" y="138">'+a*100+'</text><path stroke="'+(a?"#e1eaea":"#92abad")+'" d="M'+x(a)+' 9v107"/>').join("")+'</g>'+
    items.map(([t,v],i)=>{
      if(!v?.ci95)return "";
      const y=i*52+35,color=i?"#435f99":"#05766b",a=x(v.ci95[0]),b=x(v.ci95[1]),c=x(v.difference);
      return '<text x="5" y="'+(y+6)+'" fill="#173541" font-size="16">'+t+'</text>'+
        '<path d="M'+a+" "+y+"H"+b+"M"+a+" "+(y-7)+"v14M"+b+" "+(y-7)+'v14" fill="none" stroke="'+color+'" stroke-width="2"/>'+
        '<circle cx="'+c+'" cy="'+y+'" r="6" fill="'+color+'"/><text text-anchor="end" fill="'+color+'" x="530" y="'+(y+6)+'" font-size="18">'+delta(v.difference*100,1)+'</text>';
    }).join("")+'</svg>';
}
function comparison(){
  const stats=D.comparisons?.[stage]?.[pair];
  if(!stats?.n){$("paired").innerHTML='<p class="empty paper">尚无完整配对结果，可在逐场对照中查看已核验的轨迹。</p>';return;}
  const cells=Object.entries(outcomes).map(([key,title])=>'<button class="paper '+(key==="gained"?"gain":key==="lost"?"loss":"")+'" data-filter="'+key+'">'+title+'<strong>'+stats[key]+'</strong></button>');
  const measures=[["严格完成率","strict",100],["平均清除率","clearance",100],["平均轮差","rounds",1],["轮差中位数","median_rounds",1],["后缀推理秒差","suffix_inference_s",1],["墙钟秒差","total_wall_s",1]];
  const fields=measures.filter(x=>stats["delta_"+x[1]]&&!(stage==="fresh"&&x[1]==="suffix_inference_s"));
  const interval=table(["配对指标","净差","95% 区间"],fields.map(([name,k,m])=>{
    const d=stats["delta_"+k]; return tr([name,delta(d.difference*m),d.ci95?.map(v=>delta(v*m)).join(" 至 ")||"—"]);
  }));
  const shared=stats.shared;
  $("paired").innerHTML='<div class="counts">'+cells.join("")+'</div><div class="stats"><section class="paper"><h3>配对差值 · 百分点</h3>'+ciPlot(stats)+
    '<p>横线表示 95% 区间，圆点为配对均值差。严格完成净增 '+delta(stats.net,0)+' 场，双侧精确 McNemar 检验 p = '+num(stats.mcnemar_p,5)+'。</p>'+
    '<p>共同成功 '+shared.n+' 场。'+(shared.n?"该子集的轮数均差为 "+delta(shared.delta_rounds.difference)+(shared.delta_total_wall_s?"，整场耗时均差为 "+delta(shared.delta_total_wall_s.difference)+" 秒":"")+"。该子集有选择偏差。":"无法比较成功子集的成本。")+'</p></section>'+
    '<div class="paper scroll">'+interval+'</div></div>';
}
function cases(){
  const [cand,base]=pair.split("-"),query=$("seedSearch").value.trim(),f=$("result").value,flag=$("signal").value;
  const body=[];
  for(const n of seeds(stage)){
    const rr=forSeed(stage,n),b=rr.find(r=>r.group===cand),a=rr.find(r=>r.group===base);
    if(!b||!String(n).includes(query))continue;
    const cat=outcome(a,b),t=b.trigger_kind;
    if(flag&&(flag==="none"?t:!t?.startsWith(flag)))continue;
    if(f&&!({strict:b.strict,fail:!b.strict,wrong:b.wrong,gap:b.evidence_gap,limit:b.request_limit}[f]??(cat===f)))continue;
    body.push(tr(['<button data-seed="'+n+'">'+n+' ↗</button>',esc(categories[b.category]||b.category),t?esc(t)+" · "+b.trigger_k:"—",
      a?status(a):"—",status(b),outcomes[cat]||"—",stage==="branch"?pct(b.at_clearance,1):null,
      pct(b.clearance),a?delta((b.clearance-a.clearance)*100):"—",b.suffix_rounds,a?delta(b.rounds-a.rounds,0):"—",b.suffix_rejections,b.first_gain_round??"—"].filter(x=>x!==null)));
  }
  $("matches").textContent="匹配 "+body.length+" / "+seeds(stage).length+" 场";
  $("caseGrid").innerHTML=body.length?table(["种子","类型","候选触发",base||"对照",cand,"配对",...(stage==="branch"?["接管清除"]:[]),"候选清除","清除差 (pp)",stage==="branch"?"后缀轮":"全程轮","轮差","候选拒绝","首次有效吸引轮"],body):'<p class="empty">当前筛选下没有可显示场景。</p>';
}
function archive(){
  const query=$("sourceFilter").value.toLowerCase().trim();
  const list=rows.filter(r=>r.key.toLowerCase().includes(query));
  $("archive").innerHTML=table(["批次","场景","配置","结局","原始文件"],list.map(r=>{
    const x=D.index[r.key];
    return tr([labels[r.stage],'<button data-open="'+r.key+'">'+r.seed+' ↗</button>',badge(r.group),status(r),
      '<div class="links">'+x.files.map(f=>link(x.path+"/"+f,f)).join("")+'</div>']);
  }));
}


const pending=new Map();
window.showCase=data=>pending.get(data.key)?.(data);
function loadTrace(r){
  return new Promise((resolve,reject)=>{
    const script=document.createElement("script");
    pending.set(r.key,resolve);
    script.src=D.index[r.key].script;
    script.onerror=()=>{pending.delete(r.key);script.remove();reject(new Error("无法读取 "+script.src));};
    script.onload=()=>{pending.delete(r.key);script.remove();};
    document.head.appendChild(script);
  });
}
const canonical=v=>Array.isArray(v)?v.map(canonical):v&&typeof v==="object"?Object.fromEntries(Object.keys(v).sort().map(k=>[k,canonical(v[k])])):v;
const signature=x=>JSON.stringify(canonical(x?.finish?["finish",x.status]:x));
function divergence(){
  if(traces.length!==2)return null;
  for(let i=0;i<Math.min(...traces.map(t=>t.turns.length));i++){
    if(signature(traces[0].turns[i].command)!==signature(traces[1].turns[i].command))return i+1;
  }
  return traces[0].turns.length!==traces[1].turns.length?Math.min(...traces.map(t=>t.turns.length))+1:null;
}
const traceRow=t=>rows.find(r=>r.key===t.key);
function verdict(){
  const rr=forSeed(current.st,current.n),branch=current.st==="branch";
  $("verdict").innerHTML='<div class="scroll paper">'+table(["配置","结局","总清除","触发轮",...(branch?["接管清除","后缀增益","后缀轮数"]:["全程轮数"]),"关泵","撤离","复查","执行保护","已接受碰撞"],
   rr.map(r=>tr([badge(r.group)+titles[r.group],status(r),pct(r.clearance),r.trigger_kind?esc(r.trigger_kind)+" · "+r.trigger_k:"—",
    ...(branch?[pct(r.at_clearance),delta(100*r.suffix_gain_ratio)+" pp"]:[]),r.suffix_rounds,...["active_off","retreat","review","safety_stop"].map(k=>r[k]?"有":"无"),r.collision])))+'</div>';
  const diff=divergence();
  const story=D.diagnoses[current.st+"_"+current.n];
  const context=story?.pairs?.[$("matchup").value];
  $("diagnosis").innerHTML=story?'<p class="sub">'+esc(story.text)+'</p>'+(context?'<p class="note">'+esc(context.text)+'</p>':""):"";
  $("firstChange").textContent=traces.length===2?(diff?"第 "+diff+" 轮首次动作不同":"可比较轮次内动作相同"):"单组复核";
  let stops=[["起点",1],["首个输入差异",context?.first_prompt_round],["首个历史差异",context?.first_history_round],["首个动作分歧",diff]];
  for(const t of traces){
    const r=traceRow(t),g=r.group;
    if(r.trigger_k)stops.push([g+" 触发",r.trigger_k],[g+" 触发后",r.trigger_k+1]);
    stops.push([g+" 首次运动",r.first_motion_round],[g+" 首次吸入",r.first_gain_round],
      [g+" 达 90%",r.post90_round],[g+" 末关泵",r.post_pump_round],[g+" 终止",r.rounds]);
  }
  $("jump").innerHTML=stops.filter(([name,n])=>n).map(([label,n])=>'<button data-go="'+n+'">'+label+" · "+n+'</button>').join("");
  $("round").max=$("seek").max=Math.max(...traces.map(t=>t.turns.length));
  draw();
  showRound(diff||(rr[0].k?rr[0].k+1:1));
}
async function openTrace(st,n,compare){
  const batch=forSeed(st,n);
  if(!batch.length)return;
  current={st,n};
  const options=[];
  for(let i=0;i<batch.length;i++)for(let j=i+1;j<batch.length;j++)options.push(batch[j].group+"-"+batch[i].group);
  if(!options.length)options.push(batch[0].group);
  const choice=options.includes(compare)?compare:options[0];
  $("matchup").innerHTML=options.map(k=>opt(k,k.split("-").reverse().join(" 与 "))).join("");
  $("matchup").value=choice;
  const seq=unique(rows.map(r=>r.stage+"_"+r.seed)).sort();
  $("seed").innerHTML=seq.map(id=>{
    const [st,n]=id.split("_");return opt(id,labels[st]+" · "+n);
  }).join("");
  $("seed").value=st+"_"+n;
  $("previous").disabled=$("seed").selectedIndex===0;
  $("next").disabled=$("seed").selectedIndex===seq.length-1;
  const idx=++nonce;
  $("play").hidden=true;
  $("busy").textContent="正在读取本地记录…";
  const selected=choice.split("-").reverse().map(g=>batch.find(r=>r.group===g));
  try{
    const raw=await Promise.all(selected.map(loadTrace));
    if(idx!==nonce)return;
    traces=raw;
    $("busy").textContent=labels[st]+" · "+(categories[batch[0].category]||batch[0].category)+" · "+(st==="branch"?"D 为历史参考。D1、D2 在第 "+(batch[0].k+1)+" 轮起自行生成。":"从第 1 轮独立生成。");
    verdict();
    $("play").hidden=false;
  }catch(e){if(idx===nonce)warn(e.message);}
}
function photos(t,paths){
  const ix=D.index[t.key];
  return '<div class="photos">'+paths.map(p=>{
    const path=esc(ix.path+"/"+p),frame=esc(t.frames[p]);
    return '<a target="_blank" rel="noopener" href="'+path+'"><img alt="RGB 帧 '+frame+'" src="'+path+'">帧 '+frame+' ↗</a>';
  }).join("")+'</div>';
}
function card(t){
  const r=traceRow(t),d=t.turns[round-1],index=D.index[r.key];
  const src='<div class="links">'+index.files.filter(n=>["decisions.jsonl","interactions.jsonl","replay.json","score.json","audit.json"].includes(n)).map(n=>link(index.path+"/"+n,n)).join("")+'</div>';
  const head='<div class="row"><h3>'+badge(r.group)+titles[r.group]+'</h3>'+status(r)+'</div>';
  if(!d)return '<article class="paper card">'+head+'<p class="empty">第 '+r.rounds+' 轮已结束，无后续记录。</p>'+src+'</article>';
  const c=d.context_audit||{},notes=c.notes||[],prev=t.turns[round-2],raw=d.output.raw_text;
  const phase=r.stage==="branch"?(r.group==="D"?"历史记录":round<=r.k?"重演前缀":"新后缀"):"新场生成";
  const details=[
    ["决策",phase+" · "+(d.command?.name||d.command?.status||"无效输出")],
    ["生成前剩余预算",(240-d.requests_before)+" 请求 · "+(257-round)+" 轮 · "+num(Math.max(0,75-d.start_s),3)+" 仿真秒"],
    ["输入 / 输出",d.output.input_tokens+" / "+d.output.generated_tokens+" token · "+num(d.latency_s,3)+" 秒"],
    ["实际执行",d.executed?"步骤 "+d.step+(d.feedback.ok===false?" · "+(d.feedback.error||d.feedback.code||"被拒"):" · 已执行"):"未发送至工具"],
    ["仿真时间",num(d.start_s,3)+" → "+num(d.end_s,3)+" 秒"],
    ["当前帧",(d.frame_before??"无")+" → "+(d.frame_after??"无")],
  ];
  const messages=d.msg.map(i=>t.messages[i]);
  return '<article class="paper card">'+head+details.map(([a,b])=>'<div class="row"><small>'+a+'</small><span>'+esc(b)+'</span></div>').join("")+
    '<div class="row"><small>事后清除率 / 本轮新增吸入</small><b>'+pct(d.clearance)+' · '+num(d.gain,7)+' mL</b></div>'+
    '<h3>模型原始输出</h3><pre class="raw">'+esc(raw)+'</pre>'+
    '<h3>生成时的公开记忆</h3>'+
    (notes.some(Boolean)?notes.map((note,i)=>note?'<div class="note '+(i>1?"extra":"")+'">'+esc(note)+'</div>':"").join(""):'<p class="sub">没有新增记忆。</p>')+
    '<h3>本轮输入图像</h3>'+(d.inputs.length?photos(t,d.inputs):'<p class="sub">模型本轮输入未附 RGB 图像。</p>')+
    (prev?dataBlock("上一轮实际工具反馈",prev.feedback):"")+dataBlock("本轮解析动作",d.command)+
    dataBlock("本轮反馈",d.feedback)+(d.image?detail("本轮执行后获得的图像",photos(t,[d.image])):"")+
    dataBlock("模型输入消息与历史",messages)+dataBlock("裁剪、来源及有效性",c)+
    dataBlock("场景评分与效率",r)+detail("原始证据",src)+'</article>';
}
function showRound(n){
  round=Math.max(1,Math.min(Number($("seek").max),Math.trunc(Number(n))||1));
  $("seek").value=$("round").value=round;
  $("cursor").setAttribute("transform","translate("+(48+880*round/Number($("seek").max))+" 0)");
  $("back").disabled=round===1;$("forward").disabled=round===Number($("seek").max);
  $("side").innerHTML=traces.map(card).join("");
}
function switchScene(direction){
  const key=$("seed").options[$("seed").selectedIndex+direction]?.value;
  if(!key)return;
  const [st,n]=key.split("_");
  openTrace(st,Number(n),$("matchup").value);
}
function route(){
  const name=["trace","cases","evidence"].find(k=>location.hash==="#"+k)||"overview";
  document.querySelectorAll(".page").forEach(el=>el.hidden=el.id!==name);
  document.querySelectorAll("nav a").forEach(el=>el.classList.toggle("active",el.hash==="#"+name));
  if(name==="trace"&&rows.length){
    const next=target||current||{st:stage,n:seeds(stage)[0]};
    openTrace(next.st,next.n,target?.pair||$("matchup").value||pair); target=null;
  }
  scrollTo(0,0);
}
function reset(){
  for(const k of ["seedSearch","result","signal"])$(k).value="";
  cases();
}
function init(){
  overview();loadStage(stage);
  for(const id of ["seedSearch","result","signal"])$(id).oninput=cases;
  $("reset").onclick=reset;
  $("sourceFilter").oninput=archive;
  for(const id of ["pair","compare"])$(id).onchange=e=>{loadStage(stage,e.target.value);reset();};
  $("seek").oninput=e=>showRound(e.target.value);
  $("round").onchange=e=>showRound(e.target.value);
  $("back").onclick=()=>showRound(round-1);
  $("forward").onclick=()=>showRound(round+1);
  $("seed").onchange=()=>switchScene(0);
  $("matchup").onchange=e=>openTrace(current.st,current.n,e.target.value);
  $("previous").onclick=()=>switchScene(-1);
  $("next").onclick=()=>switchScene(1);
  document.addEventListener("click",e=>{
    const b=e.target.closest("button"); if(!b)return;
    const d=b.dataset;
    if(d.stage){loadStage(d.stage);reset();}
    if(d.filter){reset();$("result").value=d.filter;cases();location.hash="#cases";}
    if(d.seed||d.open){
      const r=d.open?rows.find(x=>x.key===d.open):null;
      let choice=pair;
      if(r){
        const other=forSeed(r.stage,r.seed).find(x=>x.group!==r.group);
        if(other)choice=[r.group,other.group].sort((a,b)=>groups.indexOf(b)-groups.indexOf(a)).join("-");
      }
      target={st:r?.stage||stage,n:r?.seed||Number(d.seed),pair:choice};
      location.hash="#trace";
    }
    if(d.go)showRound(d.go);
  });
  addEventListener("hashchange",route);route();
}
try{init();}catch(e){warn("无法生成报告　"+e.message);}


function recovery(){
  const branch=stage==="branch",criteria=branch?D.selection?.criteria:D.gates;
  const gates={net:"净增",clearance:"清除差",safe:"安全",claims:"完成声明",rescue:"挽回数",retain:"保留数"};
  const blocks=[];
  if(branch){
    const strata=[];
    for(const high of [false,true])for(const good of [false,true]){
      const ref=grouped(stage,"D").filter(r=>r.at90===high&&r.strict===good);
      if(!ref.length)continue;
      const ids=new Set(ref.map(r=>r.seed));
      for(const g of arms(stage)){
        const sub=grouped(stage,g).filter(r=>ids.has(r.seed));
        if(!sub.length)continue;
        const count=k=>sub.filter(r=>r[k]).length;
        const full=x=>x.active_off&&x.retreat&&x.review;
        const prior=x=>x.at_off&&x.at_retreat&&x.at_review;
        const notReady=sub.filter(r=>!prior(r));
        strata.push(tr([high?"已达 90%":"未达 90%",good?"完成":"未完成",badge(g),sub.length,
          count("first_motion_round"),count("first_gain_round"),delta(avg(sub,"suffix_gain_ratio")*100),
          notReady.length?notReady.filter(full).length+" / "+notReady.length:"—",count("strict"),num(avg(sub,"suffix_rounds"),1)]));
      }
    }
    blocks.push('<div class="heading"><h2>接管时的清除状态</h2><span>按第 k 轮结束后的真实清除率分层</span></div>'+
      '<div class="paper scroll">'+table(["接管时","原 D","组","场数","恢复运动","继续吸到血","清除增量 (pp)","补齐证据 / 缺证","严格完成","平均后缀轮数"],strata)+'</div>'+
      '<p class="sub">补齐证据指接管时缺少主动关泵、撤离或复查记录，终止前取得全部三项。取得证据不保证最终位置、液量与完成声明符合要求。</p>');
  }
  if(criteria&&Object.keys(criteria).length){
    const names=Object.keys(gates).filter(k=>branch||!["rescue","retain"].includes(k));
    const body=Object.entries(criteria).map(([g,record])=>{
      const checks=branch?record.gates:record;
      return tr([esc(g)+(branch?" − D":""),...names.map(k=>checks[k]==null?"—":checks[k]?'<span class="pass">通过</span>':'<b class="fail">未过</b>')]);
    });
    blocks.push('<div class="heading"><h2>配置筛选条件</h2><span>每项须同时通过</span></div><div class="paper scroll">'+
      table(["配置",...names.map(k=>gates[k])],body)+'</div>'+
      '<p class="sub">要求严格完成有净增加、平均清除率下降不超过 2 个百分点、无误报与缺证完成、无已接受碰撞及新增执行保护或接管。'+
      (branch?"还须至少挽回 2 场且保留 6 场。":"若 D 未达到条件，入围方案还需单独通过对 A 的检验。")+'</p>');
  }
  if(branch){
    const links=[[12630014,"同帧定位循环"],[12630015,"低清除"],[12630019,"高清除但未结束"]]
      .filter(([n])=>seeds(stage).includes(n)).map(([n,t])=>'<button data-seed="'+n+'">'+n+' · '+t+' ↗</button>');
    if(links.length)blocks.push('<div class="trail">'+links.join("")+'</div>');
  }
  if(grouped("fresh").length===24 && !D.selection?.winner && D.run==="20261222T121814Z"){
    blocks.unshift(branch
      ? "<p><strong>没有配置入围。</strong> 两组都在 12630013 恢复有效吸引。D1 另在 12630021 顺利收尾，丢失 12630026。冻结规则把外部兜底撤离也算接管，D1 新增两场兜底，未通过。D2 挽回两场也丢失两场，且在 12630015 清除仅 40.20% 时误报完成。历史三组均无执行停机或已接受碰撞。</p>"
      : "<p><strong>建议保留 A，D 作对照。</strong> 唯一新增完成的 12810011 中，两组均未触发，清除同为 90.95%。A 报告无法完成，D 报告完成。D 在 12810004 已达标后继续下移，触发执行保护并回退，无碰撞。共同完成的 6 对中 D 平均多用 40.09 秒，尚无稳定提效证据。</p>");
  }
  $("recovery").innerHTML=blocks.join("");
}
function draw(){
  const size=Number($("seek").max),w=880,h=114;
  const x=n=>48+w*n/size,y=p=>14+h*(1-p),colors=["#096d65","#98532b"];
  const guides=[0,.5,.9,1].map(p=>'<path stroke="'+(p===.9?"#ab7f30":"#dbe6e6")+'" stroke-dasharray="5 3" d="M48 '+y(p)+'h880"/>'+
    '<text x="40" y="'+(y(p)+3)+'" text-anchor="end" font-size="12" fill="#506671">'+Math.round(p*100)+'%</text>');
  const paths=traces.map((t,j)=>{
    const points=t.turns.map(d=>"H"+x(d.round).toFixed(2)+"V"+y(d.clearance).toFixed(2)).join("");
    return '<path fill="none" stroke-width="2.8" stroke="'+colors[j]+'" '+(j?'stroke-dasharray="7 3"':'')+' d="M48 128'+points+'"/>';
  });
  const k=traceRow(traces[0]).k;
  const gate=k?'<path d="M'+x(k)+' 10v120" stroke="#ae6691" stroke-dasharray="3 2"/><text x="'+x(k)+'" y="145" text-anchor="middle" font-size="13" fill="#89416c">k = '+k+'</text>':"";
  const legend=traces.map((t,i)=>'<span style="color:'+colors[i]+'">'+(i?"┄ ":"━ ")+traceRow(t).group+'</span>').join("　");
  $("curve").innerHTML='<div class="row"><b>执行后累计清除率</b>'+legend+'<small>点击曲线切换轮次</small></div>'+
    '<svg viewBox="0 0 950 150" role="img" aria-label="执行后累计清除率曲线" style="display:block;width:100%;cursor:crosshair">'+guides.join("")+paths.join("")+gate+
    '<path id="cursor" stroke-width="1.5" stroke="#142e39" d="M0 10v120"/></svg>';
  const svg=$("curve").querySelector("svg");
  svg.onclick=e=>{
    const box=svg.getBoundingClientRect();
    showRound(Math.round(((e.clientX-box.left)/box.width*950-48)*size/w));
  };
}

