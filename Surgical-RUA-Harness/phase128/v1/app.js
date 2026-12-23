"use strict";
const $ = id => document.getElementById(id);
const all = s => [...document.querySelectorAll(s)];
const esc = value => String(value ?? "").replace(/[&<>"']/g, v =>
  ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[v]));
const label = {A:"原始 R1", B:"状态反馈", C:"组合工具", D:"进展记忆", E:"联合机制"};
const category = {single:"单池",double:"双池",triple:"三池",contrast:"大小对照",edge:"边缘",residual:"残留"};
const reason = {model_completed:"声明完成",model_unable:"报告无法完成",safety_stop:"保护停机",
  invalid_decisions:"连续无效",repeated_without_change:"原地循环",request_limit:"请求耗尽",
  round_limit:"轮数耗尽",time_limit:"仿真超时"};
const pairLabel = {gained:"新增成功",lost:"丢失成功",both:"共同成功",neither:"共同失败"};
const D = window.ruaData, groups = Object.keys(label), rows = D.rows;
const byID = Object.fromEntries(rows.map(r => [r.group+"_"+r.seed,r]));
const lookup = (g, n) => byID[g+"_"+n];
const subset = g => rows.filter(r => r.group===g);
const sum = (rr,k) => rr.reduce((a,r)=>a+Number(r[k]),0);
const avg = (rr,k) => rr.length ? sum(rr,k)/rr.length : null;
const num = (v,d=1) => Number.isFinite(v) ? v.toLocaleString("zh-CN",{minimumFractionDigits:d, maximumFractionDigits:d}) : "—";
const pct = (v,d=1) => v==null ? "—" : num(v*100,d)+"%";
const dur = v => Number.isFinite(v) ? (v>3600 ? Math.floor(v/3600)+"时" + Math.floor((v%3600)/60)+"分" :
  v>60 ? Math.floor(v/60)+"分"+Math.floor(v%60)+"秒" : num(v,0)+"秒") : "—";
const signed = (v,d=1) => (v>0?"+":"")+num(v,d);
const chip = (g,title=true)=>`<span class="arm ${g}">${g}</span>${title?label[g]:""}`;
const tr = (cells,tag="td")=>`<tr>${cells.map(v=>`<${tag}>${v}</${tag}>`).join("")}</tr>`;
const table = (head,body)=>`<table><thead>${tr(head,"th")}</thead><tbody>${body.join("")}</tbody></table>`;
const link = (path,name)=>`<a href="${esc(path)}" target="_blank" rel="noopener">${esc(name)} ↗</a>`;
const json = data=>`<pre>${esc(JSON.stringify(data,null,2))}</pre>`;
const warn = msg=>{ $("error").hidden=false; $("error").textContent=msg; };
let seed = rows[0]?.seed || D.seeds[0], group = rows[0]?.group || "A";
let trace = null, turn = 0, tab="feedback", started=false;

function overview(){
  const p=D.progress, rt=D.summary.runtime||{}, counted=rows.length;
  const reused=Object.values(D.index).filter(r=>r.historical).length;
  $("status").textContent=counted===150 ? "已完成 · 离线报告" : "进行中 · 离线快照";
  $("total").textContent=counted+" / 150";
  $("bar").value=counted;
  const timing=rt.elapsed_s??p.elapsed_s;
  $("runtime").innerHTML=`<div>历史复用 ${reused}　新测 ${counted-reused}　待补齐 ${150-counted}</div>
    <div>至轨迹验收 ${dur(timing)}${p.eta_s!=null&&counted<150?"　预计剩余 "+dur(p.eta_s):""}</div>
    ${p.active&&counted<150?`<div>快照时运行 ${esc(p.active.group)} · ${p.active.seed} · 第 ${p.active.round??0} 轮</div>`:""}
    ${p.eta_s!=null&&counted<150?`<div>${esc(p.eta_note)}</div>`:""}`;
  const e=subset("E"), n=e.length, pEA=D.summary.paired?.E_A;
  $("lede").textContent=pEA ? `E 与 A 已配对 ${pEA.n} 场。联合组新增 ${pEA.gained} 场严格成功，丢失 ${pEA.lost} 场。配对场均决策轮数变化 ${signed(pEA.delta_rounds.difference)}，墙钟变化 ${signed(pEA.delta_total_wall_s.difference)} 秒。` :
    "在相同的 30 个开发场景检验状态反馈、组合工具与进展记忆。联合组与历史基线配对后，将显示严格完成和耗时差异。";
  $("groups").innerHTML=groups.map(g=>{
    const rr=subset(g), m=rr.length, k=sum(rr,"strict");
    const source = g==="A"?(reused===m?"历史复核":`复用 ${reused} 场`):"当期新测";
    return `<tr class="${g==="E"?"accent":""}"><th>${chip(g)}<small>${source} · ${m} 场</small></th>` +
      (m ? `<td><b>${k}/${m}</b> <span class="dim">${pct(k/m,0)}</span>
        <div class="meter"><i style="width:${100*k/m}%"></i></div></td>
        <td>${pct(avg(rr,"clearance"),2)}</td><td>${num(avg(rr,"rounds"))}</td>
        <td>${num(avg(rr,"total_wall_s"),2)} s</td>
        ${["request_limit","review","wrong","forced","collision"].map(k=>`<td>${sum(rr,k)}</td>`).join("")}` :
        '<td colspan="9" class="empty">等待该组首条已核验轨迹</td>') + "</tr>";
  }).join("");
  const goals=[
    ["严格自主完成",sum(e,"strict")+"/"+n,"≥ 21/30",sum(e,"strict")>=21],
    ["平均清除率",pct(avg(e,"clearance"),2),"≥ 92%",avg(e,"clearance")>=.92],
    ["场均决策轮数",num(avg(e,"rounds")),"≤ 80 轮",avg(e,"rounds")<=80],
    ["场均墙钟",num(avg(e,"total_wall_s"),2)+" s","≤ 200 秒",avg(e,"total_wall_s")<=200],
    ["请求耗尽",sum(e,"request_limit")+"/"+n,"≤ 3/30",sum(e,"request_limit")<=3],
    ["已接受碰撞",sum(e,"collision")+" 次","0 次",sum(e,"collision")===0],
  ];
  $("goals").innerHTML=goals.map(([k,v,t,pass])=>`<div class="frame">
    <small>${k}</small><strong>${n?v:"—"}</strong><span>${t}</span>
    <b class="${n<30?"dim":pass?"yes":"no"}">${n<30?"待齐":pass?"达成":"未达"}</b></div>`).join("");
  if(counted===150 && !sum(e,"opened")) {
    const d=subset("D"), pair=D.summary.paired.D_A;
    const early=e.filter(r=>r.claim&&!r.observes&&r.rounds===6).length;
    $("findings").hidden=false;
    $("interpret").textContent=`E 有 ${early} 场未拍摄图像就于第 6 轮宣告完成，全部 ${n} 场均未开泵。用时很短，缺少可比较的成功任务。建议暂不采用 E。D 保留了进展记忆，严格完成 ${sum(d,"strict")}/${d.length}，较 A 新增 ${pair.gained} 场、丢失 ${pair.lost} 场。探索性配对检验 p = ${num(pair.mcnemar_p,3)}，仍需验证。`;
    const examples=[
      ["E_12630001","E · 6 轮无图退出"], ["E_12630000","E · 看到了积血仍未开泵"],
      ["C_12630001","C · 设备核验后缺少复查"], ["D_12630002","D · 减少查询并完成"],
      ["D_12630013","D · 间隙不足"], ["D_12630018","D · 达标后请求耗尽"]
    ];
    $("examples").innerHTML=examples.map(([key,title])=>
      `<button data-pick="${key}">${title} ↗</button>`).join("");
  }
  $("run").textContent=D.run;
  $("files").innerHTML=D.files.map(n=>link("../"+n,n)).join("");
  $("evidence").innerHTML=table(["组别","达 90%","物理达标","主动关泵","主动撤离","复查","单步证据","安全未完成","无报告","保护停机","碰撞查询","TCP 查询","运动状态查询"],
    groups.map(g=>tr([chip(g,false), ...["reached","legacy","active_off","retreat","review","strict_single",
      "safe_unable","missing_report","safety_stop","check_collision","get_tcp_pose","check_motion_status"].map(k=>{
        const rr=subset(g); return rr.length?num(sum(rr,k),0):"—";
      })])));
  costs(); suffix();
}
function costs(){
  const mode=$("aggregate").value, cohort=$("cohort").value;
  const keys=["rounds","model_requests","composite_calls","expanded","requests","executed","automatic","invalid",
    "queries","inference_s","total_wall_s","replay_s","sim_s","input_tokens","output_tokens"];
  $("cost").innerHTML=table(["组别","场数","决策轮数","主动请求","组合尝试","展开请求","计费请求","实际执行","自动读取","无效决策",
    "三类查询","推理 s","整场 s","回放 s","仿真 s","输入 token","输出 token"],
    groups.map(g=>{
      const s=D.summary.groups?.[g]?.[cohort];
      return tr([chip(g,false),s?.rounds?.n??0,...keys.map(k=>num(s?.[k]?.[mode],k.includes("tokens")?0:1))]);
    }));
  const rt=D.summary.runtime||{};
  $("costNote").textContent=(cohort==="common"?"共同成功场景需五组均有严格成功记录。":"")+
    (rt.gpu_queue_s!=null?`单卡队列 ${dur(rt.gpu_queue_s)}，新测轨迹 ${dur(rt.new_trajectory_s)}。各阶段有重叠，不能相加。`:"")+
    "数据表可左右滚动。";
}
function suffix(){
  const prefix=$("landmark").value + "_";
  $("suffix").innerHTML=table(["组别","有效场景","场均后续决策","执行工具","三类查询","推理 s","继续吸走 mL","复查","撤离"],
    groups.map(g=>{
      const rr=subset(g).filter(r=>r[prefix+"round"]!=null);
      return tr([chip(g,false),subset(g).length?rr.length+"/"+subset(g).length:"—",
        ...["rounds","executed","queries","inference_s","gain_ml","review","retreat"].map(k=>{
          const v=avg(rr,prefix+k);
          return ["review","retreat"].includes(k)?pct(v):num(v,k==="gain_ml"?5:2);
        })]);
    }));
}
function paired(){
  const g=$("compare").value, stats=D.summary.paired?.[g+"_A"];
  const both = D.seeds.filter(n=>lookup(g,n)&&lookup("A",n));
  if(!both.length||!stats){
    $("outcomes").innerHTML='<div class="frame empty">尚无已提交的同种子对照，暂不计算差值。</div>';
    $("contrasts").innerHTML=""; return;
  }
  const measures=[["strict","严格完成率","百分点",100],["clearance","实际清除率","百分点",100],
    ["rounds","决策轮数","轮",1],["total_wall_s","整场墙钟","秒",1]];
  const report = measures.map(([k,title,unit,f])=>{
    const item=stats["delta_"+k];
    if(!item?.ci95) return "";
    return tr([title,signed(item.difference*f,2)+" "+unit, item.ci95.map(x=>signed(x*f,2)).join(" 至 "),item.n]);
  });
  const shared=stats.shared;
  const before=shared.before.total_wall_s.mean, after=shared.after.total_wall_s.mean;
  $("outcomes").innerHTML=`<div class="choices counts">${Object.keys(pairLabel).map(k=>
    `<button class="frame ${k}" data-pair="${k}">${pairLabel[k]}<strong>${stats[k]}</strong> / ${stats.n}</button>`).join("")}</div>
    <div class="frame scroll">${table(["配对指标",g+" − A","95% 自助法区间","场景数"],report)}</div>
    <p class="note">严格完成的双侧精确检验 p = ${num(stats.mcnemar_p,4)}。共同成功 ${shared.n} 场${shared.n?`，场均墙钟 A 为 ${num(before)} 秒，${g} 为 ${num(after)} 秒。`:"，无法比较成功子集的效率。"}小样本结果供开发诊断。</p>`;
  const filter=$("pairFilter").value;
  const body=both.map(n=>{
    const a=lookup("A",n), b=lookup(g,n);
    const k=a.strict?(b.strict?"both":"lost"):(b.strict?"gained":"neither");
    if(filter && k!==filter) return "";
    return tr([`<button data-pick="${g}_${n}">${n} ↗</button>`,category[a.category],
      `<b class="${k==="gained"?"yes":k==="lost"?"no":""}">${pairLabel[k]}</b>`,
      pct(a.clearance), pct(b.clearance), signed((b.clearance-a.clearance)*100),
      signed(b.rounds-a.rounds,0),signed(b.total_wall_s-a.total_wall_s),esc(reason[b.reason]||b.reason)]);
  }).filter(Boolean);
  $("contrasts").innerHTML=body.length ? table(["种子","场景","严格完成","A 清除率",g+" 清除率",
    "差值（百分点）","轮数差","墙钟差 s",g+" 终止"],body) : '<div class="empty">此筛选条件下没有配对场景</div>';
}


function route(){
  const page=["paired","trace","sources"].find(s=>location.hash==="#"+s) || "overview";
  all(".panel").forEach(p=>p.hidden=p.id!==page);
  all("nav a").forEach(el=>el.classList.toggle("active",el.hash==="#"+page));
  if(page==="paired") paired();
  if(page==="trace" && !started && rows.length){ started=true; pick(group+"_"+seed); }
  scrollTo({top:0});
}
function matrix(){
  $("seed").innerHTML=D.seeds.map(n=>`<option value="${n}" ${!groups.some(g=>lookup(g,n))?"disabled":""}>${n} · ${category[lookup("A",n)?.category]||"待核验"}</option>`).join("");
  $("matrix").innerHTML="<span>组别</span>"+D.seeds.map(n=>`<span>${String(n).slice(-2)}</span>`).join("")+
    groups.map(g=>chip(g,false)+D.seeds.map(n=>{
      const r=lookup(g,n), state=r?(r.strict?"严格完成":"未严格完成"):"尚无结果";
      return `<button class="cell ${!r?"none":r.strict?"ok":"miss"}" data-pick="${g}_${n}" ${!r?"disabled":""}
        title="${g} · ${n} · ${state}" aria-label="${g} ${n} ${state}">${!r?"":r.strict?"✓":"·"}</button>`;
    }).join("")).join("");
}
function pick(key){
  const row=byID[key];
  if(!row)return;
  group=row.group; seed=row.seed;
  $("seed").value=seed;
  $("prevSeed").disabled=D.seeds.indexOf(seed)===0;
  $("nextSeed").disabled=D.seeds.indexOf(seed)===D.seeds.length-1;
  all("#matrix button").forEach(b=>b.classList.toggle("active",b.dataset.pick===key));
  $("comparison").innerHTML=groups.map(g=>{
    const r=lookup(g,seed);
    return `<button data-pick="${g}_${seed}" class="frame ${g===group?"active":""}" ${!r?"disabled":""}>
      <span>${chip(g)}</span>${r?
        `<b class="${r.strict?"yes":"no"}">${r.strict?"严格完成":esc(reason[r.reason]||r.reason)}</b>
        <span>清除 ${pct(r.clearance,2)}</span><small>${r.rounds} 轮 · ${num(r.total_wall_s)} 秒</small>`
        :"<span>尚无结果</span>"}</button>`;
  }).join("");
  trace=null; turn=0;
  $("inspect").hidden=true;
  $("loading").textContent="正在载入本地轨迹…";
  let script=document.createElement("script");
  script.src=D.index[key].script;
  script.onload=()=>script.remove();
  script.onerror=()=>{if(group+"_"+seed===key)$("loading").textContent="未找到轨迹文件，请检查报告目录。";script.remove();};
  document.head.append(script);
}
window.ruaTrace=data=>{
  if(group+"_"+seed!==data.key) return;
  trace=data;
  const r=byID[data.key], src=D.index[data.key];
  $("loading").textContent="";
  $("inspect").hidden=false;
  $("origin").textContent=src.historical?"历史复用 · Phase 12.6":"本次新测 · Phase 12.8";
  $("rawLinks").innerHTML=src.files.map(f=>link(src.dir+"/"+f,f)).join("");
  const checks=[["legacy","物理条件"],["active_off","主动关泵"],["retreat","主动撤离"],["review","有效复查"],["claim","声明完成"]];
  const flags=checks.map(([key,k])=>`<span class="${r[key]?"yes":"no"}">${r[key]?"✓":"×"} ${k}</span>`);
  if(r.forced)flags.push('<span class="no">系统兜底</span>');
  if(r.wrong)flags.push('<span class="no">误报完成</span>');
  $("verdict").innerHTML=`<div class="flex"><b>${chip(group)} · ${seed} · ${esc(reason[r.reason]||r.reason)}</b>
    <span class="score">${flags.join("")}</span></div>${data.metrics.model_finish?`<p>模型陈述　${esc(data.metrics.model_finish.reason)}</p>`:""}`;
  $("seek").max=data.turns.length;
  $("calls").innerHTML=data.turns.map(d=>`<option value="${d.round}">${d.round}. ${esc(action(d))}</option>`).join("");
  $("thumbnails").innerHTML=data.frames.map(f=>`<button data-round="${f.round}" title="第 ${f.round} 轮 · 帧 ${f.frame}">
    <img src="${esc(src.dir+"/"+f.image)}" alt="帧 ${f.frame}"><small>${f.round} 轮</small></button>`).join("");
  all("#jumps button").forEach(b=>{
    const mode=b.dataset.jump;
    b.disabled=mode.startsWith("post") ? !r[mode+"_round"] :
      mode==="fail" ? !data.turns.some(failure) : mode==="combo" ? !data.turns.some(x=>x.composite) : false;
  });
  show(1);
};
function action(d){return d.command?.name||d.command?.status||"无效决策";}
function failure(d){return d.atoms.some(a=>!a.feedback.ok) || d.composite?.feedback.ok===false;}
function show(j){
  if(!trace)return;
  const t=trace.turns, k=Math.min(Math.max(Number(j),1),t.length);
  turn=k;
  const d=t[k-1], out=d.output, row=byID[trace.key];
  $("counter").textContent=`第 ${k} / ${t.length} 轮`;
  $("seek").value=k; $("calls").value=k;
  $("back").disabled=k===1; $("forward").disabled=k===t.length;
  $("clock").textContent=`仿真 ${num(d.start_s,3)} → ${num(d.end_s,3)} 秒　·　${num(d.latency_s,2)} 秒推理`;
  $("action").textContent=action(d);
  $("latency").textContent=out.input_tokens+" → "+out.generated_tokens+" token";
  $("raw").textContent=out.raw_text??out.text??"无文本输出";
  const f=trace.frames.filter(x=>x.round<=k).at(-1), live=f&&f.frame===d.frame_after;
  $("frameLabel").textContent=f?`帧 ${f.frame} · 采于第 ${f.round} 轮`:"未采集";
  $("frame").innerHTML=f?`<a href="${esc(D.index[trace.key].dir+"/"+f.image)}" target="_blank" rel="noopener"><img alt="原始 RGB 帧 ${f.frame}" src="${esc(D.index[trace.key].dir+"/"+f.image)}"></a>`:'<span>截至此轮尚无 RGB 观测</span>';
  $("freshness").textContent=f?(live?"此轮结束时有效":"此轮结束时已失效"):"尚无观测依据";
  $("freshness").className=live?"yes":"dim";
  all("#thumbnails button").forEach(b=>b.classList.toggle("active",Number(b.dataset.round)===f?.round));
  all("[data-tab]").forEach(b=>b.classList.toggle("active",b.dataset.tab===tab));
  let box="";
  if(tab==="feedback"){
    if(d.composite)box+=`<details><summary>组合计划及最终反馈 · ${d.composite.feedback.ok?"完成":"未完成"}</summary>${json(d.composite)}</details>`;
    box+=d.atoms.map(a=>{
      const called=a.executed?`原子 ${a.step}`:"未发送", src={model:"模型",composite:"组合",emergency:"紧急关泵"}[a.source]||a.source;
      return `<details open><summary>${a.substep_index}　${esc(a.command?.name||action(d))}　<span class="${a.feedback.ok?"yes":"no"}">${a.feedback.ok?"成功":"未通过"}</span></summary>
      <small>${esc(src)} · ${called} · 计费 ${a.charged} · 帧 ${a.frame_before??"—"} → ${a.frame_after??"—"} · ${num(a.execution_s,4)} s</small>
      ${json({command:a.command,feedback:a.feedback,stop:a.stop})}</details>`;
    }).join("");
  } else if(tab==="memory"){
    const notes=(d.context.notes||[]).filter(Boolean);
    box+=notes.length ? `<h4>本轮提供的补充信息</h4>${notes.map(n=>`<p>${esc(n)}</p>`).join("")}` :
      "<p>本轮未注入状态反馈或进展记忆。</p>";
    box+=`<details open><summary>上下文、字段来源及裁剪</summary>${json(d.context)}</details>`;
  } else {
    box+=`<p>以下信息由独立评价器计算，未提供给模型。</p>${json({strict:row.strict,
      review:row.review,active_off:row.active_off,retreat:row.retreat,claim:row.claim,
      forced:row.forced,reason:row.reason,clearance:row.clearance,...trace.metrics,replay:trace.replay})}`;
  }
  $("content").innerHTML=box;
  $("content").scrollTop=0;
}
function jump(mode){
  if(!trace)return;
  if(mode==="start")return show(1);
  if(mode==="end")return show(trace.turns.length);
  if(mode.startsWith("post"))return show(byID[trace.key][mode+"_round"]);
  const t=trace.turns, next=t.slice(turn).concat(t.slice(0,turn)).find(mode==="fail"?failure:d=>d.composite);
  if(next)show(next.round);
}
function switchSeed(n){
  if(!lookup(group,n))group=groups.find(g=>lookup(g,n))||"A";
  pick(group+"_"+n);
}
function init(){
  overview(); matrix();
  $("aggregate").onchange=costs; $("cohort").onchange=costs; $("landmark").onchange=suffix;
  $("compare").onchange=()=>{$("pairFilter").value="";paired();};
  $("pairFilter").onchange=paired;
  $("seed").onchange=e=>switchSeed(Number(e.target.value));
  $("prevSeed").onclick=()=>switchSeed(seed-1);
  $("nextSeed").onclick=()=>switchSeed(seed+1);
  $("seek").oninput=e=>show(e.target.value);
  $("calls").onchange=e=>show(e.target.value);
  $("back").onclick=()=>show(turn-1);
  $("forward").onclick=()=>show(turn+1);
  document.addEventListener("click",e=>{
    const button=e.target.closest("button");
    if(!button)return;
    const data=button.dataset;
    if(data.pair){$("pairFilter").value=data.pair; paired();}
    if(data.pick){
      started=true;
      if(location.hash!=="#trace")location.hash="#trace";
      pick(data.pick);
    }
    if(data.jump)jump(data.jump);
    if(data.tab){tab=data.tab; show(turn);}
    if(data.round)show(data.round);
  });
  addEventListener("hashchange",route);
  route();
}
try{init();}catch(e){warn("报告加载失败　"+e.message);}

