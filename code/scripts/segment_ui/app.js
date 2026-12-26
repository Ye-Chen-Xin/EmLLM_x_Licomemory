"use strict";
const $ = id => document.getElementById(id);
const esc = value => String(value).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const unique = list => [...new Set(list)];
const fields = {version:"版本",group:"实验组",model:"模型",mode:"分割方法",cid:"对话",sid:"Session"};
const badge = tag => `<b class="${tag}">${tag.toUpperCase()}</b>`;
const selector = (values, value, name, id) => `<label data-name="${name}"><select aria-label="${name}" id="${id}">${values.map(v =>
  `<option value="${esc(v)}" ${value===v?"selected":""}>${esc(v==="*"?"全部":v)}</option>`).join("")}</select></label>`;
const card = (title, actions, body) => `<article><div class="title"><h2>${title}</h2>${actions}</div>${body}</article>`;
let rows, page="compare", epoch=0, differences=true, scope="session", basis="rate", split=false;
let sides=["v3.3.1","v3.3.2"].map(version=>({version,group:"message_C",mode:"SMC_RATIO",cid:"c0",sid:"D13"}));
const cache = new Map();
async function get(url){
  const res=await fetch(url);
  if(!res.ok) throw Error("结果未通过校验或文件不可用，请切换实验组。");
  return res.json();
}
async function run(key){
  if(!cache.has(key)){
    const result=await get("/run/"+key);
    if(cache.size>=20) cache.delete(cache.keys().next().value);
    cache.set(key,result);
  }
  return cache.get(key);
}

function addNavigation(select, name){
  const label=select.parentElement;
  const group=document.createElement("div");
  group.className="stepper";
  label.before(group);
  group.append(label);
  const first=select.options[0].value==="*"?1:0;
  const last=select.options.length-1;
  for(const step of [-1,1]){
    const previous=step<0;
    const target=select.value==="*"?(previous?last:first):select.selectedIndex+step;
    const button=document.createElement("button");
    button.type="button";
    button.textContent=previous?"‹":"›";
    button.title=(previous?"上一个":"下一个")+name;
    button.setAttribute("aria-label",button.title);
    button.disabled=target<first || target>last;
    button.onclick=()=>{
      select.selectedIndex=target;
      select.dispatchEvent(new Event("change",{bubbles:true}));
    };
    if(previous) group.prepend(button);
    else group.append(button);
  }
}

function pick(side,i){
  let pool=rows;
  let html=badge(i?"b":"a");
  for(const [k,name] of Object.entries(fields)){
    if(k==="sid") break;
    const values=unique(pool.map(r=>r[k]));
    if(k==="version") values.reverse();
    if(k==="cid") values.sort((a,b)=>a.localeCompare(b,"en",{numeric:true}));
    if(!values.includes(side[k])) side[k]=values[0];
    pool=pool.filter(r=>r[k]===side[k]);
    html+=selector(values, side[k],name,k+i);
  }
  side.key=pool[0].key;
  return html;
}

async function render(unlinked=false){
  const seq=++epoch;
  const dual=page==="compare";
  for(const tab of ["single","compare","versions","graphs"]) $(tab).classList.toggle("on",tab===page);
  $("links").hidden=!dual;
  $("choices").hidden=page==="versions" || page==="graphs";
  $("content").innerHTML="";
  $("status").textContent="";
  if(page==="graphs") return showGraphs($("content"),sides[0]);
  if(page==="versions") return overview();
  const active=sides.slice(0,dual?2:1);
  const picks=active.map(pick);
  const locked=dual && $("sync").checked;
  if(locked){
    sides[1].cid=sides[0].cid;
    picks[1]=pick(sides[1],1);
    if(sides[1].cid!==sides[0].cid) $("sync").checked=false;
  }
  $("choices").innerHTML='<div class="pick heads"><span></span>'+Object.values(fields).map(n=>`<span>${n}</span>`).join("")+"</div>"+
    picks.map((p,i)=>`<div class="pick">${p}<div id="slot${i}"></div></div>`).join("");
  active.forEach((s,i)=>Object.keys(fields).slice(0,-1).forEach(k=>{
    if(k==="cid") addNavigation($(k+i),fields.cid);
    $(k+i).onchange=e=>{
      s[k]=e.target.value;
      if(k==="cid" && dual && $("sync").checked){
        const other=$("cid"+(1-i));
        if(Array.from(other.options).some(option=>option.value===s.cid)) sides[1-i].cid=s.cid;
        else {
          $("sync").checked=false;
          return render(true);
        }
      }
      render();
    };
  }));
  $("status").textContent="正在校验并读取分割结果…";
  try{
    const data=await Promise.all(active.map(s=>run(s.key)));
    if(seq!==epoch) return;
    data.forEach((d,i)=>{
      const s=active[i], values=["*",...d.sessions.map(x=>x.sid)];
      if(i && $("sync").checked) s.sid=sides[0].sid;
      if(!values.includes(s.sid)){
        s.sid=values[1];
        if(i) $("sync").checked=false;
      }
      $("slot"+i).innerHTML=selector(values,s.sid,"Session","sid"+i);
      addNavigation($("sid"+i),fields.sid);
      $("sid"+i).onchange=e=>{
        s.sid=e.target.value;
        if(dual && $("sync").checked) sides[1-i].sid=s.sid;
        render();
      };
    });
    $("status").textContent=unlinked || (locked&&!$("sync").checked)?"另一组缺少对应对话或 Session，已解除同步。":"";
    display(data);
  }catch(err){if(seq===epoch) $("status").textContent=err.message;}
}

function stats(sessions){
  const c={};
  for(const s of sessions) for(const [k,v] of Object.entries(s.counts)) c[k]=(c[k]||0)+v;
  return [
    ["切点数",c.cuts],
    ...(wholeMessages?[["回放事件数",c.messageEvents],["共享消息数",c.shared],["原始事件数",c.events]]:[["事件数",c.events]]),
    ["初始候选",c.initial],
    ["句末 / 换行对齐",c.aligned,1],["轮次起点",c.turn,1],
    ["词内切分",c.inside,-1],["标点前切分",c.punct,-1],
    ["说话人冒号前",c.colon,-1],["词内撇号前",c.apostrophe,-1],
    ["每事件字符",wholeMessages?c.eventChars/c.messageEvents:c.chars/c.events,0,2],["字符数",c.chars],["Tokens",c.tokens],
    ["PPL",c.valid?Math.exp(c.nll/c.valid):NaN,0,4],
    ...(sides.slice(0,page==="compare"?2:1).some(s=>s.version==="context_pilot")?[
      ["召回更新",c.recall],["排序召回",c.ranked],["RoPE 外推 Session",c.extrapolated]
    ]:[])
  ].map(([name,value,dir=0,places=0])=>({
    name,dir,count:value,places:dir?2:places,value:dir?100*value/c.cuts:value
  }));
}
function metrics(groups,comparable=true){
  const [a,b]=groups.map(stats);
  const body=a.map((item,i)=>{
    const {name,dir,places}=item;
    const pair=b?[item,b[i]]:[item];
    const byCount=dir && basis==="count";
    const digits=byCount?0:places;
    const nums=pair.map(t=>byCount?t.count:Number(t.value.toFixed(digits)));
    const valid=b && comparable && nums.every(Number.isFinite);
    const delta=valid?Number((nums[1]-nums[0]).toFixed(digits)):NaN;
    let winner=-1;
    if(valid && dir && nums[0]!==nums[1]){
      const best=dir>0?Math.max(...nums):Math.min(...nums);
      winner=nums.indexOf(best);
    }
    const cells=pair.map((t,j)=>{
      const rate=Number.isFinite(t.value)?t.value.toFixed(places)+(dir?"%":""):"—";
      const main=byCount?t.count:rate;
      const note=dir?` <small>(${byCount?rate:t.count})</small>`:"";
      return `<td><span class="${winner===j?"win":""}">${main}</span>${note}</td>`;
    }).join("");
    const diff=valid?(delta>0?"+":"")+delta.toFixed(digits)+(dir&&!byCount?" pp":""):"—";
    return `<tr><td>${name} ${dir>0?"↑":dir<0?"↓":""}</td>${cells}${b?`<td>${diff}</td>`:""}</tr>`;
  }).join("");
  return `<table><thead><tr><th>统计指标</th><th>${badge("a")}</th>${b?'<th>'+badge("b")+'</th><th>B − A</th>':""}</tr></thead><tbody>${body}</tbody></table>
    <div class="pad"><small>↑ 取较高值，↓ 取较低值。按${basis==="count"?"次数比较，括号内为占比":"占比比较，括号内为次数，pp 表示百分点"}。占比以全部切点为分母。仅高亮较优主值，相等或缺失时不标绿。</small></div>`;
}

const countsCache=new Map();
let statsRequest=0;
async function renderStats(data,selected){
  const request=++statsRequest, box=$("metrics");
  const active=()=>request===statsRequest && box.isConnected;
  if(scope!=="dataset"){
    box.innerHTML=metrics(scope==="conversation"?data.map(d=>d.sessions):selected);
    return;
  }
  const runs=data.map((_,i)=>rows.filter(r=>["version","group","model","mode"].every(k=>r[k]===sides[i][k])));
  const total=unique(rows.map(r=>r.cid)).length;
  const keys=unique(runs.flat().map(r=>r.key));
  try{
    for(const [i,key] of keys.entries()){
      if(!countsCache.has(key)){
        box.innerHTML=`<div class="pad">正在读取分割结果 ${i+1} / ${keys.length}…</div>`;
        const d=await run(key);
        countsCache.set(key,d.sessions.map(({counts})=>({counts})));
        if(!active()) return;
      }
    }
    const groups=runs.map(list=>list.flatMap(r=>countsCache.get(r.key)));
    const comparable=runs.length===1 || runs[0].length===runs[1].length &&
      runs[0].every(r=>runs[1].some(other=>other.cid===r.cid));
    const coverage=runs.map((list,i)=>`${badge(i?"b":"a")} <strong>${esc(sides[i].mode)}</strong> · ${list.length}/${total} 个对话 · ${groups[i].length} 个 Session${list.length<total?"（部分数据）":""}`).join("<br>");
    box.innerHTML=`<div class="pad"><small>${coverage}${comparable?"":"<br>两组覆盖的对话不同，暂不计算差值或判优。"}</small></div>`+metrics(groups,comparable);
  }catch(err){
    if(active()) box.textContent="数据集汇总失败，未显示不完整结果。"+err.message;
  }
}
function flatten(obj,prefix="",out={}){
  for(const [k,v] of Object.entries(obj)){
    const path=prefix?prefix+"."+k:k;
    if(v && typeof v==="object" && !Array.isArray(v) && Object.keys(v).length) flatten(v,path,out);
    else out[path]=JSON.stringify(v);
  }
  return out;
}
function params(data){
  const [a,b]=data.map(d=>flatten(d.params));
  const keys=unique([...Object.keys(a),...Object.keys(b||{})]);
  const diff=keys.filter(k=>b && a[k]!==b[k]);
  const list=b&&differences?diff:keys;
  return card("当前分割参数"+(b?" · "+diff.length+" 项差异":""),
    b?`<label><input type="checkbox" id="diff" ${differences?"checked":""}> 只看差异</label>`:"",
    `<div class="scroll"><table class="params"><thead><tr><th>参数路径</th><th>A</th>${b?"<th>B</th>":""}</tr></thead><tbody>${list.map(k=>
    `<tr class="${diff.includes(k)?"diff":""}"><td>${esc(k)}</td>${(b?[a,b]:[a]).map(o=>`<td>${esc(o[k]??"—")}</td>`).join("")}</tr>`).join("")}</tbody></table></div>
    <div class="pad"><small>${!diff.length&&b?"两组记录的参数一致。 ":""}active 为当前方法的覆盖配置，segment 包含各方法的原始配置。— 表示未记录。</small></div>`);
}

function transcript(s,tag,index,other,merged,linked){
  const chars=Array.from(s.text);
  const a=new Set(s.cuts), b=new Set(other?other.cuts:[]);
  const positions=unique([...a,...(merged||linked?b:[])]).sort((x,y)=>x-y);
  const kind=p=>a.has(p)?(b.has(p)?"ab":tag):"b";
  const id=p=>"mark-"+tag+"-"+index+"-"+p;
  function movement(session,p,t){
    const moves=session.offsets[p];
    const detail=moves?moves.map(n=>n<0?"左移 "+(-n):n>0?"右移 "+n:"未偏移").join(" / ")+" token":"无偏移记录";
    return t.toUpperCase()+" "+detail;
  }
  const label=p=>[esc(s.sid),"字符 "+p,a.has(p)&&movement(s,p,tag),b.has(p)&&movement(other,p,tag==="a"?"b":"a")].filter(Boolean).join(" · ");
  function track(points,t){
    return `<div class="track">${badge(t)}${points.map(p=>
      `<button class="${kind(p)}" style="left:${100*p/chars.length}%" data-jump="${id(p)}" title="${label(p)}" aria-label="${label(p)}"></button>`).join("")}</div>`;
  }
  let last=0, text="";
  for(const p of positions){
    text+=esc(chars.slice(last,p).join(""));
    // Reserve exactly the same inline space on both sides, even for one-sided cuts.
    if(linked && !a.has(p)) text+='<span class="cut-space" aria-hidden="true"></span>';
    else text+=`<button class="cut ${kind(p)}" id="${id(p)}" title="${label(p)}" data-jump="${id(p)}">${kind(p).toUpperCase()}</button>`;
    last=p;
  }
  return `<h3>${merged?"":badge(tag)+" "}${esc(s.sid)}　${esc(s.time)} · ${chars.length} 字符</h3>`+
    track(s.cuts,tag)+(merged?track(other.cuts,"b"):"")+text+esc(chars.slice(last).join(""));
}

let direction="all", wholeMessages=false;
const directions={all:"全部",left:"← 左偏移",right:"右偏移 →",zero:"未偏移",missing:"无偏移记录"};
function matches(session,p){
  if(direction==="all") return true;
  const moves=session.offsets[p];
  if(direction==="missing") return !moves;
  return moves && moves.some(n=>direction==="left"?n<0:direction==="right"?n>0:n===0);
}

function linkPanes(container,proportional){
  const panes=container.querySelectorAll(".scroll");
  const autoScroll=[null,null];
  const cursor=document.createElement("div");
  cursor.className="mirror-pointer";
  cursor.hidden=true;
  cursor.setAttribute("aria-hidden","true");
  cursor.innerHTML='<svg width="20" height="25" viewBox="0 0 20 25"><path d="M1 1L18 14H11L15 22L11 24L7 16L1 21Z" fill="currentColor" stroke="white" stroke-width="1.5" stroke-linejoin="round"/></svg>';
  container.append(cursor);
  panes.forEach((pane,i)=>{
    const peer=panes[1-i];
    pane.onscroll=()=>{
      if(autoScroll[i]===pane.scrollTop) return;
      const fraction=pane.scrollTop/Math.max(1,pane.scrollHeight-pane.clientHeight);
      const y=proportional?Math.round(fraction*(peer.scrollHeight-peer.clientHeight)):pane.scrollTop;
      if(y!==peer.scrollTop){
        peer.scrollTop=y;
        autoScroll[1-i]=peer.scrollTop;
      }
    };
    pane.addEventListener("pointermove",e=>{
      if(e.pointerType==="touch") return;
      const from=pane.getBoundingClientRect(), to=peer.getBoundingClientRect();
      const box=container.getBoundingClientRect();
      const x=e.clientX-from.left, y=e.clientY-from.top;
      cursor.hidden=x<0 || x>=peer.clientWidth || y<0 || y>=peer.clientHeight;
      cursor.style.color=i?"var(--b)":"var(--a)";
      cursor.style.transform=`translate(${to.left-box.left+x}px,${to.top-box.top+y}px)`;
    });
    const hide=()=>{cursor.hidden=true;};
    pane.addEventListener("pointerleave",hide);
    pane.addEventListener("pointercancel",hide);
  });
}

function eventTranscript(s,tag){
  const chars=Array.from(s.text);
  if(!wholeMessages && !s.savedRanges){
    const bounds=chars.length?[0,...s.cuts,chars.length]:[0];
    const events=bounds.slice(1).map((end,i)=>{
      const start=bounds[i];
      return `<div class="event"><strong>事件 ${i+1}</strong> · 字符 [${start}, ${end})<div class="message"><span>${esc(chars.slice(start,end).join(""))}</span></div></div>`;
    }).join("");
    return `<h3>${badge(tag)} ${esc(s.sid)} · ${s.counts.events} 个事件 · 原始切分</h3>${events}`;
  }
  const messages=s.messages.map(([a,z,id],i)=>({
    text:esc(chars.slice(a,z).join("")),id:esc(id??("M"+(i+1)))
  }));
  const events=s.ranges.map(([start,end],i)=>{
    const lines=messages.slice(start,end).map((m,j)=>{
      const index=start+j;
      const shared=(i>0 && index<s.ranges[i-1][1]) ||
        (i+1<s.ranges.length && index>=s.ranges[i+1][0]);
      return `<div class="message${shared?" shared":""}"><small>${m.id}${shared?" · 共享":""}</small><span>${m.text}</span></div>`;
    }).join("");
    return `<div class="event"><strong>事件 ${i+1}</strong> · ${end-start} 条消息${lines}</div>`;
  }).join("");
  return `<h3>${badge(tag)} ${esc(s.sid)} · ${s.ranges.length} 个事件 · ${s.counts.shared} 条共享消息${s.savedRanges?" · 已后处理":""}</h3>${events}`;
}

function paneControl(i){
  const events=!!sides[i].events;
  return `<div class="pane-control">${badge(i?"b":"a")}<div class="switch">
    <button data-view="${i}" value="cuts" aria-pressed="${!events}" class="${events?"":"on"}">切点</button>
    <button data-view="${i}" value="events" aria-pressed="${events}" class="${events?"on":""}">分割事件</button>
  </div></div>`;
}

function display(data){
  const selected=data.map((d,i)=>d.sessions.filter(s=>sides[i].sid==="*"||s.sid===sides[i].sid));
  const visible=selected.map(group=>group.map(s=>({...s,cuts:s.cuts.filter(p=>matches(s,p))})));
  const [a,b]=visible;
  const aligned=b && sides[0].cid===sides[1].cid && a.length===b.length &&
    a.every((s,i)=>s.sid===b[i].sid && s.text===b[i].text);
  const hasEvents=selected.some((_,i)=>sides[i].events);
  const showShared=hasEvents && (wholeMessages || selected.some(group=>group.some(s=>s.savedRanges)));
  const allEvents=selected.every((_,i)=>sides[i].events);
  const merged=aligned && !split && !hasEvents;
  const linked=aligned && !merged && $("sync").checked;
  const count=arr=>arr.reduce((n,s)=>n+s.cuts.length,0);
  let legend=badge("a")+" "+count(a);
  if(aligned){
    const same=a.reduce((n,s,i)=>{
      const other=new Set(b[i].cuts);
      return n+s.cuts.filter(p=>other.has(p)).length;
    },0);
    legend=badge("a")+" 独有 "+(count(a)-same)+"　"+badge("b")+" 独有 "+(count(b)-same)+"　"+badge("ab")+" 共同 "+same;
  }else if(b) legend+="　"+badge("b")+" "+count(b)+"　原文或范围不同，分别显示";
  const panes=(merged?[a]:visible).map((group,i)=>{
    const tag=i?"b":"a";
    const events=sides[i].events;
    const body=group.map((s,j)=>events?eventTranscript(s,tag):
      transcript(s,tag,j,aligned?visible[1-i][j]:null,merged,linked&&!hasEvents)).join("");
    return `<div class="scroll ${events?"event-pane":"text"}">${body}</div>`;
  }).join("");
  const controls=`<div class="row"><label><input type="checkbox" id="wholeMessages" ${wholeMessages?"checked":""}> 按完整消息回放</label>
    ${aligned? `<button id="layout">${merged?"并排显示":"叠加显示切点"}</button>`:""}</div>`;
  const filters=`<div class="offsets" role="group" aria-label="按偏移方向筛选">${Object.entries(directions).map(([key,name])=>
      `<button value="${key}" aria-pressed="${direction===key}">${name}</button>`).join("")}</div>
      <div class="row"><span>${legend}</span><small>${visible.some(count)?"点击轨道定位，悬停查看偏移量":"当前范围无匹配切点"}</small></div>`;
  const viewer=card(linked?(hasEvents?"并排查看 · 按比例滚动":"原文切点 · 滚动与指针同步"):"原文与事件",controls,
    `<div class="pad">
      ${allEvents?"":filters}
      <small>${showShared?"黄色表示相邻事件共享的消息。":""}${allEvents?"":"偏移筛选仅影响切点标记与图例。"}</small>
      <div class="pane-controls">${selected.map((_,i)=>paneControl(i)).join("")}</div>
    </div>
    <div class="${!merged&&b?"split":""}">${panes}</div>`);
  const summary=card("数据统计",`<div class="row">
    <select id="scope" aria-label="统计范围"><option value="session">当前 Session</option><option value="conversation">整段对话</option><option value="dataset">完整数据集（当前方法）</option></select>
    <select id="basis" aria-label="判优依据"><option value="rate">按占比</option><option value="count">按次数</option></select>
    </div>`,'<div id="metrics" style="overflow:auto"></div>');
  $("content").innerHTML='<div class="grid">'+viewer+summary+"</div><div id='params'>"+params(data)+"</div>";
  $("wholeMessages").onchange=e=>{
    wholeMessages=e.target.checked;
    if(wholeMessages && !hasEvents) selected.forEach((_,i)=>sides[i].events=true);
    display(data);
  };
  document.querySelectorAll("[data-view]").forEach(button=>button.onclick=()=>{
    sides[Number(button.getAttribute("data-view"))].events=button.value==="events";
    if(hasEvents) split=true;
    display(data);
  });
  if(linked) linkPanes(document.querySelector(".split"),hasEvents);
  function updateStats(){
    renderStats(data,selected);
  }
  document.querySelectorAll("[data-jump]").forEach(button=>button.onclick=handleAction);
  document.querySelectorAll(".offsets button").forEach(button=>button.onclick=()=>{
    direction=button.value;
    display(data);
  });
  updateStats();
  $("scope").value=scope;
  $("basis").value=basis;
  $("scope").onchange=e=>{scope=e.target.value;updateStats();};
  $("basis").onchange=e=>{basis=e.target.value;updateStats();};
  if(aligned) $("layout").onclick=()=>{
    if(hasEvents) sides.forEach(s=>s.events=false);
    split=merged;
    display(data);
  };
  if(b) $("params").onchange=e=>{differences=e.target.checked;$("params").innerHTML=params(data);};
}

const paramNames={
  context_scope:"上下文范围","event_kv.enabled":"事件召回","event_kv.n_mem":"召回预算",
  first_event_min_tokens:"首段保护",search_radius_right:"右搜索半径",search_radius:"搜索半径",
  tie_break:"同分选择",include_role:"包含角色",surprisal_threshold_gamma:"γ",
  min_block_size:"最小块",max_block_size:"最大块",exc_block_size:"执行块",
  graph_precision:"图精度",search_policy:"搜索策略",update_unit:"更新单位",
  kv_cache:"KV 缓存",kv_offload:"KV 卸载",attention_sink:"注意力汇聚"
};
const natural=(a,b)=>a.localeCompare(b,"en",{numeric:true});
function versionValues(samples){
  const configs=samples.map(r=>flatten(r.summary));
  const keys=unique(configs.flatMap(c=>Object.keys(c)));
  return Object.fromEntries(keys.map(k=>[k,unique(configs.map(c=>c[k]??"")).sort(natural)]));
}
function valueText(values){
  return (values||[""]).map(v=>{
    if(v==="") return "—";
    return ({true:"开",false:"关",null:"空"})[v]??String(JSON.parse(v));
  }).join(" / ");
}
function versionDetails(samples,current){
  const configs=new Map();
  for(const r of samples){
    const id=JSON.stringify([r.group,r.model,r.summary]);
    if(!configs.has(id)) configs.set(id,[]);
    configs.get(id).push(r);
  }
  const variable=samples[0].version==="context_pilot"
    ?["context_scope","event_kv.enabled","event_kv.n_mem"]
    :Object.keys(current).filter(k=>current[k].length>1);
  const tr=[...configs.values()].map(group=>{
    const row=group[0], values=flatten(row.summary);
    const methods=group.map(r=>`<option value="${esc(r.key)}">${esc(r.mode)}</option>`).join("");
    const cells=variable.map(k=>`<td>${esc(valueText([values[k]??""]))}</td>`).join("");
    return `<tr><td>${esc(row.group)}</td><td>${esc(row.model)}</td>${cells}
      <td><select aria-label="分割方法">${methods}</select></td>
      <td><button data-side="0">A</button><button data-side="1">B</button></td></tr>`;
  }).join("");
  return `<div class="scroll"><table class="summary"><thead><tr>${["实验组","模型",...variable.map(k=>paramNames[k]||k),"方法","载入"].map(n=>"<th>"+esc(n)+"</th>").join("")}</tr></thead><tbody>${tr}</tbody></table></div>`;
}

function overview(){
  const samples=rows.filter(r=>r.summary);
  const versions=unique(samples.map(r=>r.version)).sort((a,b)=>
    Number(a==="context_pilot")-Number(b==="context_pilot") || natural(a,b));
  const groups=versions.map(v=>samples.filter(r=>r.version===v));
  const values=groups.map(versionValues);
  const body=versions.map((version,i)=>{
    const pilot=version==="context_pilot";
    const current=values[i], prev=pilot?null:values[i-1];
    const keys=prev?unique([...Object.keys(current),...Object.keys(prev)]):[];
    const changes=keys.filter(k=>JSON.stringify(current[k])!==JSON.stringify(prev[k])).map(k=>
      `<span title="${esc(k)}">${esc(paramNames[k]||k)}　<del>${esc(valueText(prev[k]))}</del> → <strong>${esc(valueText(current[k]))}</strong></span>`);
    return `<details class="version"><summary><b>${esc(version)}</b>
      <div class="changes">${pilot?"跨 Session 上下文实验 · reset 基线来自 v3.4.2 / message_C":changes.join("")||(prev?"分割参数无变化":"起始版本")}</div></summary>
      ${versionDetails(groups[i],current)}</details>`;
  }).reverse().join("");
  $("content").innerHTML=card("版本参数差异 · "+versions.length+" 个版本",
    "<small>与上一可用版本比较，— 表示未记录。展开版本选择实验组、模型和方法。</small>",body);
  document.querySelectorAll(".summary button").forEach(button=>button.onclick=e=>{
    button.setAttribute("data-key",button.closest("tr").querySelector("select").value);
    handleAction(e);
  });
}
function handleAction(e){
  const [jump,side,key]=["jump","side","key"].map(k=>e.target.getAttribute("data-"+k));
  if(jump){
    document.querySelectorAll(".focus").forEach(el=>el.classList.remove("focus"));
    document.querySelectorAll(`.track button[data-jump="${jump}"]`).forEach(point=>point.classList.add("focus"));
    $(jump).classList.add("focus");
    $(jump).scrollIntoView({block:"center"});
  }
  if(key){
    const row=rows.find(r=>r.key===key);
    sides[side]={...row,sid:sides[side].sid,events:sides[side].events};
    $("sync").checked=false;
    page="compare";
    render();
  }
};
async function start(){
  try{
    rows=await get("/index");
    if(!rows.length){
      page="graphs";
      for(const id of ["single","compare","versions"]) $(id).disabled=true;
    }
    $("total").textContent=unique(rows.map(r=>r.version)).length+" 个版本　 /　 "+rows.filter(r=>!r.alias).length+" 份结果";
    for(const tab of ["single","compare","versions","graphs"]) $(tab).onclick=()=>{page=tab;render();};
    $("sync").onchange=()=>render();
    $("swap").onclick=()=>{sides.reverse();render();};
    render();
  }catch(err){$("status").textContent=err.message;}
}
start();
