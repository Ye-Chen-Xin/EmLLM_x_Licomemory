"use strict";

// Index actual (Chunk, event) pairs. A shared Chunk is not proof that every
// entity and triple from it belongs to every event that overlaps it.
function indexGraphLayers(nodes,edges){
  const sources=new Map(), facts=new Map(), endpoints=new Map(), incident=new Map();
  function append(map,id,value){
    if(!map.has(id)) map.set(id,[]);
    map.get(id).push(value);
  }
  for(const [from,to,label] of edges){
    if(label==="覆盖"){
      const pair=[to,from];
      append(sources,from,pair);
      append(sources,to,pair);
    }else if(label==="主语" || label==="宾语"){
      const [entity,relation]=label==="主语"?[from,to]:[to,from];
      if(!endpoints.has(relation)) endpoints.set(relation,[]);
      endpoints.get(relation)[label==="主语"?0:1]=entity;
      append(incident,entity,relation);
    }
  }
  nodes.forEach((node,id)=>{
    for(const [chunk,event] of node.paths||[]){
      append(facts,chunk,id);
      append(facts,event,id);
    }
  });

  return function layers(id,byChunk=null){
    const scope=nodes[id].kind;
    const entities=new Set(), triples=new Set(), events=new Set(), chunks=new Set();
    const paths=new Map();
    function source([chunk,event]){
      chunks.add(chunk);
      events.add(event);
    }
    for(const pair of sources.get(id)||[]){
      if(byChunk===null || byChunk===pair[0]) source(pair);
    }
    let candidates=facts.get(id)||[];
    if(scope==="relation") candidates=[id];
    if(scope==="entity") candidates=[id,...(incident.get(id)||[])];
    for(const fact of new Set(candidates)){
      const pairs=nodes[fact].paths.filter(([chunk,event])=>
        (scope!=="event"||event===id) && (scope!=="chunk"||chunk===id) &&
        (byChunk===null||byChunk===chunk));
      if(!pairs.length && (byChunk!==null || scope==="event" || scope==="chunk")) continue;
      paths.set(fact,pairs);
      pairs.forEach(source);
      if(nodes[fact].kind==="entity") entities.add(fact);
      else{
        triples.add(fact);
        for(const endpoint of endpoints.get(fact)||[]){
          if(endpoint!==undefined) entities.add(endpoint);
        }
      }
    }
    if(scope==="event") events.add(id);
    if(scope==="chunk") chunks.add(id);
    if(scope==="entity") entities.add(id);
    const sorted=set=>[...set].sort((a,b)=>a-b);
    return {events:sorted(events),chunks:sorted(chunks),entities:[...entities],
            triples:[...triples],endpoints,paths};
  };
}

// Each tab mount owns its requests and navigation history. Old responses cannot
// replace a new graph or a different tab.
let graphPreference;
async function showGraphs(root,side){
  root.innerHTML='<div id="graph-view">正在查找已完成的图谱…</div>';
  const mount=$("graph-view");
  const names={entity:"实体",relation:"关系",chunk:"Chunk",event:"事件"};
  const chip=kind=>`<span class="node-chip ${kind}">${names[kind]}</span>`;
  let catalog;
  try{
    catalog=await get("/graphs");
  }catch{
    mount.textContent="图谱目录加载失败，请刷新后重试。";
    return;
  }
  if(!mount.isConnected) return;
  if(!catalog.length){
    mount.textContent="未找到同时包含 graph、events 和 source 的已完成图谱。";
    return;
  }
  const groupName=r=>r.version+" / "+r.group;
  const groups=unique(catalog.map(groupName));
  const suggested=catalog.find(r=>side.group?.split("/").includes("post-messages-"+r.group));
  const preferred=graphPreference||{group:groupName(suggested||catalog[0]),cid:side.cid};
  mount.innerHTML=`
    <form id="graph-form" class="graph-form">
      <label>图谱组<select id="g-group">${groups.map(g=>`<option>${esc(g)}</option>`).join("")}</select></label>
      <label>对话<select id="g-cid"></select></label>
      <label>检索方式<select id="g-method"><option value="keyword">关键词</option><option value="semantic">语义检索</option></select></label>
      <label>节点类型<select id="g-kind"><option value="all">全部类型</option>${Object.entries(names).map(([k,v])=>`<option value="${k}">${v}</option>`).join("")}</select></label>
      <label class="graph-query">搜索内容<input id="g-query" type="search" maxlength="512" placeholder="输入关键词、实体、消息 ID 或问题" autocomplete="off"></label>
      <label>Top K<input id="g-k" type="number" required min="1" max="100" value="10"></label>
      <button class="primary" id="g-go" disabled>搜索</button>
    </form>
    <div class="row graph-note"><small id="g-info" aria-live="polite"></small><small id="g-hint"></small></div>
    <div class="graph-layout">
      <article class="g-results"><div class="title"><h2>检索结果</h2><small id="g-count"></small></div><div id="g-list"></div></article>
      <article class="g-network"><div class="title"><div class="switch graph-mode" aria-label="图谱视图"><button id="g-layers" class="on" aria-pressed="true">三层图</button><button id="g-neighbours" aria-pressed="false">一跳图</button></div><div class="row"><button id="g-back" disabled>← 返回</button><button id="g-home" disabled>回到命中项</button></div></div>
        <div id="g-map"></div></article>
      <article class="g-detail"><div class="title"><h2>节点详情</h2><span id="g-type"></span></div><div id="g-detail"></div></article>
    </div>
    <dialog id="g-source"><div class="title"><h2>对话原文</h2><button id="g-anchor">定位命中消息</button><button id="g-close">关闭 ×</button></div><div id="g-full"></div></dialog>`;

  const group=$("g-group"), cid=$("g-cid"), query=$("g-query"), kind=$("g-kind"), method=$("g-method");
  let index, graph, current, hit, history=[], request=0;
  let incoming, outgoing, pages, filters, layers, chunkFilter;
  let layered=true;
  const nodes=()=>graph.nodes;
  const snippet=(s,len=95)=>s.length>len?s.slice(0,len)+"…":s;
  const brief=n=>n.kind==="relation"?`强度 ${n.strength??"—"} · 权重 ${n.weight??"—"}`:n.summary||n.text||n.category||"";
  function connectionText(id){
    if(nodes()[id].kind==="event"){
      const view=layers(id);
      return view.entities.length+" 实体 · "+view.triples.length+" 关系 · "+view.chunks.length+" Chunk";
    }
    return (incoming[id].length+outgoing[id].length)+" 条直接连接";
  }
  function refreshCids(value){
    const choices=catalog.filter(r=>groupName(r)===group.value).sort((a,b)=>natural(a.cid,b.cid));
    cid.innerHTML=choices.map(r=>`<option value="${r.key}" title="${esc(r.path)}">${esc(r.cid)}</option>`).join("");
    cid.value=(choices.find(r=>r.cid===value)||choices[0]).key;
  }
  function reset(){
    current=hit=null;
    history=[];
    for(const id of ["g-list","g-map","g-detail","g-count","g-type"]) $(id).innerHTML="";
    $("g-back").disabled=$("g-home").disabled=true;
  }
  async function load(){
    const ticket=++request;
    reset();
    index=catalog.find(r=>r.key===cid.value);
    graphPreference={group:group.value,cid:index.cid};
    graph=null;
    $("g-go").disabled=true;
    $("g-info").textContent="正在校验图谱和原文…";
    $("g-hint").textContent="";
    try{
      const result=await get("/graph/"+index.key);
      if(!mount.isConnected||request!==ticket) return;
      graph=result;
      incoming=nodes().map(()=>[]);
      outgoing=nodes().map(()=>[]);
      for(const [src,dst,label] of graph.edges){
        incoming[dst].push({id:src,label:label.replace(/^下一/,"上一")});
        outgoing[src].push({id:dst,label});
      }
      layers=indexGraphLayers(graph.nodes,graph.edges);
      method.options[1].disabled=!graph.semantic;
      if(!graph.semantic) method.value="keyword";
      $("g-info").textContent=Object.entries(names).map(([k,v])=>nodes().filter(n=>n.kind===k).length+" "+v).join("　·　");
      $("g-go").disabled=false;
      search();
    }catch{
      if(mount.isConnected && request===ticket) $("g-info").textContent="图谱或原文校验失败，请切换图谱组。";
    }
  }
  async function search(){
    if(!graph || !$("graph-form").reportValidity()) return;
    const ticket=++request;
    reset();
    const args={query:query.value.trim(),method:method.value,kind:kind.value,k:Number($("g-k").value)};
    const semantic=args.method==="semantic";
    const scoreLabel=!args.query?"连接数":semantic?"余弦相似度":"相关分";
    $("g-hint").textContent=semantic ? (["chunk","event"].includes(args.kind)?
      "取关联实体或关系的最高余弦相似度":"本地 BGE-M3 · 仅检索有向量的实体和关系"):
      "按词频与短语匹配排序，留空按连接数浏览"+(graph.semantic?"":" · 当前环境未启用语义模型");
    $("g-list").innerHTML='<div class="pad">'+(semantic&&args.query?"正在本地编码查询，首次加载较慢…":"正在搜索…")+'</div>';
    try{
      const response=await fetch("/search/"+index.key,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(args)});
      if(!response.ok) throw Error();
      const result=await response.json();
      if(!mount.isConnected || ticket!==request) return;
      $("g-count").textContent=result.hits.length+" / "+result.total;
      $("g-list").innerHTML=result.hits.map(([id,score],i)=>{
        const n=nodes()[id], text=brief(n);
        const meta=n.ids?n.ids.length+" 条消息 · "+n.date:unique(n.paths.map(p=>p[0])).length+" 个来源 Chunk";
        return `<button class="g-hit" data-id="${id}">
          <span class="row"><span>#${i+1}　${chip(n.kind)}</span><small>${scoreLabel} ${args.query?score.toFixed(3):score}</small></span>
          <strong>${esc(snippet(n.title,95))}</strong><span class="g-snippet">${esc(snippet(text))}</span>
          <small>${esc(meta)} · ${connectionText(id)}</small></button>`;
      }).join("")||'<div class="pad">没有匹配项。请尝试其他关键词或节点类型。</div>';
      $("g-list").scrollTop=0;
      if(result.hits.length) select(result.hits[0][0],true);
    }catch{
      if(mount.isConnected && ticket===request) $("g-list").innerHTML='<div class="pad">检索失败，请重试或切换为关键词搜索。</div>';
    }
  }
  function select(id,fromResults=false,back=null){
    if(fromResults){
      hit=id;
      history=[];
    }else if(!back && current!==null && id!==current){
      history.push({id:current,chunkFilter,pages,filters});
    }
    current=id;
    chunkFilter=back?.chunkFilter??null;
    pages=back?.pages||[0,0];
    filters=back?.filters||["",""];
    $("g-back").disabled=!history.length;
    $("g-home").disabled=current===hit;
    mount.querySelectorAll(".g-hit").forEach(el=>el.classList.toggle("selected",+el.getAttribute("data-id")===hit));
    draw();
    detail();
  }
  function drawLayers(){
    const all=layers(current);
    const view=chunkFilter===null?all:layers(current,chunkFilter);
    const {events,chunks,entities,triples,paths,endpoints}=view;
    const node=id=>nodes()[id];
    const attrs=id=>`data-id="${id}" class="layer-node ${node(id).kind}${current===id?" chosen":""}"`;
    const empty=text=>`<small class="layer-empty">${text}</small>`;
    function entity(id){
      if(id===undefined) return '<small>缺失</small>';
      return `<button ${attrs(id)} title="${esc(node(id).title)}">${esc(node(id).title)}</button>`;
    }
    function eventCard(id){
      const n=node(id);
      return `<button ${attrs(id)}><strong>${esc(n.title)}</strong> <small>${esc(n.date)} · ${n.ids.length} 条消息</small>
        <span title="${esc(n.summary)}">${esc(n.summary||"无摘要")}</span>
        ${n.keys?`<small title="${esc(n.keys)}">关键词　${esc(n.keys)}</small>`:""}</button>`;
    }
    function triple(id){
      const [sub,obj]=endpoints.get(id)||[];
      const refs=unique(paths.get(id).map(([c])=>c));
      const evidence=refs.map(c=>`<button ${attrs(c)} title="${esc(node(c).title)}">#${esc(node(c).ref)}</button>`).join("");
      return `<div class="triple-line" data-fact="${id}">
        ${entity(sub)}<span>→</span>
        <button ${attrs(id)} title="${esc(node(id).title)}">${esc(node(id).relation)}</button>
        <span>→</span>${entity(obj)}<div class="evidence">${evidence||"—"}</div></div>`;
    }
    function chunkCard(id){
      const n=node(id);
      return `<button ${attrs(id)} title="${esc(n.text)}"><strong>${esc(n.title)}</strong>
        <small>${esc(n.ids.join(" · "))}</small><span>${esc(n.text)}</span></button>`;
    }
    const filter=all.chunks.length<2?"":`<select id="layer-source" aria-label="按来源 Chunk 筛选">
      <option value="">全部来源</option>${all.chunks.map(id=>
        `<option value="${id}" ${id===chunkFilter?"selected":""}>${esc(node(id).title)}</option>`).join("")}</select>`;
    const map=$("g-map");
    map.innerHTML=`<div class="layer-stack">
      <div class="graph-layer">
        <div class="row"><strong>① ${index.group==="original"?"Session":"事件"}摘要 · ${events.length}</strong>${filter}</div>
        <div class="layer-events">${events.map(eventCard).join("")||empty("无关联摘要")}</div>
      </div>
      <div class="layer-connector">↕</div>
      <div class="graph-layer">
        <div class="row"><strong>② 实体 · ${entities.length}　关系 · ${triples.length}</strong><small>来源 # 为 Chunk 编号</small></div>
        <div class="layer-entities">${entities.map(entity).join("")||empty("无关联实体")}</div>
        <div class="layer-relations">${triples.map(triple).join("")||empty("此范围没有关联三元组")}</div>
      </div>
      <div class="layer-connector">↕</div>
      <div class="graph-layer">
        <div class="row"><strong>③ 原文 Chunk · ${chunks.length}</strong><small>点击查看上下文</small></div>
        <div class="layer-chunks">${chunks.map(chunkCard).join("")||empty("无来源 Chunk")}</div>
      </div>
      <small>按已记录的来源路径展示。共享 Chunk 中的事实可能关联多个事件。</small>
    </div>`;
    if($("layer-source")) $("layer-source").onchange=e=>{
      chunkFilter=e.target.value===""?null:Number(e.target.value);
      drawLayers();
    };
    // Trace the selected triple's own sources, including parallel triples.
    function trace(id){
      const related=new Set((paths.get(id)||[]).flat());
      for(const btn of map.querySelectorAll(".layer-events button,.layer-chunks button")){
        btn.classList.toggle("traced",related.has(Number(btn.getAttribute("data-id"))));
      }
    }
    for(const row of map.querySelectorAll(".triple-line")){
      row.onmouseenter=row.onfocusin=()=>trace(Number(row.getAttribute("data-fact")));
      row.onmouseleave=row.onfocusout=()=>trace(null);
    }
  }

  const directions=["上游","下游"];
  const perPage=5;
  function draw(){
    $("g-map").classList.toggle("layered",layered);
    if(layered) return drawLayers();
    const sets=[incoming[current],outgoing[current]];
    const groups=sets.map((edges,i)=>{
      const filtered=edges.filter(e=>!filters[i]||e.label===filters[i]);
      const start=pages[i]*perPage;
      const options=unique(edges.map(e=>e.label));
      const picker=`<select aria-label="${directions[i]}关系" data-filter="${i}"><option value="">${directions[i]} · ${edges.length}</option>${options.map(l=>`<option ${filters[i]===l?"selected":""}>${esc(l)}</option>`).join("")}</select>`;
      const pager=`<div class="pager"><button data-page="${i}" value="-1" ${start===0?"disabled":""}>‹</button>
        <small>${filtered.length?pages[i]+1:0} / ${Math.ceil(filtered.length/perPage)}</small>
        <button data-page="${i}" value="1" ${start+perPage>=filtered.length?"disabled":""}>›</button></div>`;
      return {picker,pager,edges:filtered.slice(start,start+perPage)};
    });
    let lines="",buttons="";
    function tile(id,x,y,role,center=false){
      const n=nodes()[id];
      const title=role==="主语"?n.title.split(" → ").slice(1).join(" → "):role==="宾语"?n.title.split(" → ").slice(0,2).join(" → "):n.title;
      if(n.kind==="relation" && role==="主语") role="发出";
      if(n.kind==="relation" && role==="宾语") role="指向";
      return `<button data-id="${id}" title="${esc(n.title)}" class="node ${n.kind}${center?" center":""}" style="left:${x}%;top:${y}%">
        <span>${names[n.kind]}${role?" · "+esc(role):""}</span><strong>${esc(title)}</strong></button>`;
    }
    groups.forEach(({edges},i)=>{
      edges.forEach(({id,label},j)=>{
        const y=50+(j-(edges.length-1)/2)*20;
        buttons+=tile(id,i?85:15,y,label);
        const d=i?`M 640 250 C 670 250 680 ${5*y} 710 ${5*y}`:`M 290 ${5*y} C 320 ${5*y} 330 250 360 250`;
        lines+=`<path d="${d}" marker-end="url(#tip)"/>`;
      });
    });
    const arrow='<defs><marker id="tip" markerWidth="7" markerHeight="7" refX="6" refY="3" orient="auto"><path fill="#8496b5" stroke="none" d="M0 0L6 3L0 6Z"/></marker></defs>';
    $("g-map").innerHTML=`<div class="row">${groups[0].picker}${groups[1].picker}</div>
      <div class="network"><svg viewBox="0 0 1000 500" preserveAspectRatio="none" aria-hidden="true" stroke="#8496b5" stroke-width="2" fill="none">${arrow}${lines}</svg>
      ${buttons}${tile(current,50,50,"",true)}</div>
      <div class="row">${groups[0].pager}${groups[1].pager}</div>
      <small>点击节点展开关联。箭头表示关系方向、来源归属或先后顺序。</small>`;
    $("g-map").querySelectorAll("select").forEach((el,i)=>el.onchange=()=>{
      filters[i]=el.value;pages[i]=0;draw();
    });
  }
  function messages(list,ids){
    return list.map(([id,text])=>`<div class="origin-line${ids.has(id)?" match":""}"><small>${esc(id)}</small><div>${esc(text)}</div></div>`).join("");
  }
  function sourcePreview(n){
    const all=graph.sessions[n.sid].messages;
    const ids=new Set(n.ids);
    const first=all.findIndex(([id])=>ids.has(id));
    const last=all.findIndex(([id])=>id===n.ids.at(-1));
    const stored=n.sourceDiffers?`<details><summary>存档文本与原文有差异，查看存档</summary><p>${esc(n.text)}</p></details>`:"";
    const nearby=messages(all.slice(Math.max(0,first-2),last+3),ids);
    const neighbours=[...incoming[current],...outgoing[current]].filter(e=>nodes()[e.id].kind===n.kind);
    return `<div class="g-near">${neighbours.map(({id})=>`<button data-id="${id}">${id<current?"← 上一":"下一"}${names[n.kind]}${id>current?" →":""}</button>`).join("")}</div>
      <div class="row"><strong>局部原文</strong><button id="g-jump" class="primary">跳转到原文 ↗</button></div>
      <small>${esc(n.sid)} · ${esc(n.date)} · ${n.ids.length} 条消息</small>${stored}
      <div class="local-copy">${nearby}</div>`;
  }
  function openSource(){
    const n=nodes()[current];
    const ids=new Set(n.ids);
    const dialog=$("g-source");
    $("g-full").innerHTML=Object.entries(graph.sessions).map(([sid,s])=>
      `<h3>${esc(index.cid)} · ${esc(sid)}　${esc(s.time)}</h3>${messages(s.messages,n.sid===sid?ids:new Set())}`).join("");
    dialog.showModal();
    $("g-anchor").onclick=()=>$("g-full").querySelector(".match").scrollIntoView({block:"center"});
    $("g-anchor").click();
  }
  function detail(){
    const n=nodes()[current];
    $("g-type").innerHTML=chip(n.kind);
    const info=[["实体类别",n.category],["关系强度",n.strength],["权重",n.weight],
      ["一跳上游 / 下游",incoming[current].length+" / "+outgoing[current].length],
      ["主题",n.themes],["关键词",n.keys],["节点 ID",n.ref]];
    const fields=info.filter(([,v])=>v!=null && v!=="").map(([label,v])=>`<dt>${label}</dt><dd>${esc(v)}</dd>`).join("");
    let content;
    if(n.ids){
      content=sourcePreview(n)+(n.summary?`<h4>事件摘要</h4><p>${esc(n.summary)}</p>`:"");
    }else{
      const paths=n.paths.map(([chunk,event])=>`<div class="path-pair"><button data-id="${chunk}">${esc(nodes()[chunk].title)}</button>
        <span>←</span><button data-id="${event}">${esc(nodes()[event].title)}</button></div>`).join("");
      content=(n.text?`<p>${esc(n.text)}</p>`:"")+`<h4>来源路径 · ${n.paths.length}</h4>
        <small>点击 Chunk 或事件查看对应原文。</small>${paths||"<p>无已记录来源</p>"}`;
    }
    $("g-detail").innerHTML=`<h2>${esc(n.title)}</h2><dl>${fields}</dl>${content}`;
    $("g-detail").scrollTop=0;
    if(n.ids){
      $("g-jump").onclick=openSource;
      const local=$("g-detail").querySelector(".local-copy");
      local.scrollTop=Math.max(0,local.querySelector(".match").offsetTop-62);
    }
  }
  mount.onclick=e=>{
    const b=e.target.closest("button");
    if(!b) return;
    if(b.hasAttribute("data-id")){
      select(Number(b.getAttribute("data-id")),b.classList.contains("g-hit"));
    }else if(b.hasAttribute("data-page")){
      pages[Number(b.getAttribute("data-page"))]+=Number(b.value);
      draw();
    }
  };
  for(const id of ["g-layers","g-neighbours"]){
    $(id).onclick=()=>{
      layered=id==="g-layers";
      for(const button of mount.querySelectorAll(".graph-mode button")){
        button.classList.toggle("on",button.id===id);
        button.setAttribute("aria-pressed",String(button.id===id));
      }
      if(current!==null) draw();
    };
  }
  $("g-home").onclick=()=>select(hit,true);
  $("g-back").onclick=()=>{
    const last=history.pop();
    if(last) select(last.id,false,last);
  };
  $("g-close").onclick=()=>$("g-source").close();
  $("graph-form").onsubmit=e=>{e.preventDefault();search();};
  group.onchange=()=>{refreshCids(index.cid);load();};
  cid.onchange=load;
  method.onchange=kind.onchange=search;
  if(groups.includes(preferred.group)) group.value=preferred.group;
  refreshCids(preferred.cid);
  await load();
}
