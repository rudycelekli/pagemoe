"use strict";
const el=id=>document.getElementById(id);
function node(tag,text="",style=""){
  const n=document.createElement(tag);
  n.textContent=text;
  if(style)n.className=style;
  return n;
}
const names={stripe:"Stripe","stripe-plain":"Stripe Plain",plain:"Plain",stock1:"Draft 1",stock2:"Draft 2"};
const clocks={first_id_ms:"First token",first_visible_ms:"First text",wall_ms:"Wall time"};
const median=vs=>{
  vs.sort((a,b)=>a-b);
  return (vs[Math.floor((vs.length-1)/2)]+vs[Math.floor(vs.length/2)])/2;
};
const pct=x=>(100*Math.abs(x)).toFixed(1)+"%";
const saved=x=>pct(x)+(x>=0?" less":" more");
const sec=v=>(v/1000).toFixed(2);
function mount(db){
  const q=new URLSearchParams(location.search);
  const studies=db.studies;
  const runs=[...new Set(studies.map(g=>g.host.run))];
  const title=g=>(g.host.size==="14B"?"14B":"32B")+" · "+(g.host.task==="garden"?"Email":"Python");
  const set=(id,allowed,fallback)=>{el(id).value=allowed.includes(q.get(id))?q.get(id):fallback;};
  const panel=db.panel;
  el("choice").hidden=panel;
  el("switch").hidden=db.local;
  el("switch").textContent=panel?"See the native builds and all controls →":"See the AVX2 follow-up →";
  el("switch").href=panel?"stripe.html":"?study=panel";
  el("raw").href=panel?"panel.json":"stripe.json";
  el("protocol").textContent=db.local?"These timings come from your own runs.":panel?
    "AVX2 follow-up · One initial file read before timing. Each timed request verifies the weights again. Four VMs compare the revised kernel with llama.cpp Draft 1.":
    "Native builds · Two batches of four VMs each, with an initial cache eviction request. Compare the original kernel with llama.cpp.";
  set("arm",panel?["draft"]:["draft","plain","best"],"draft");
  set("size",db.local?[]:["14B","32B-Q2"],"all");
  set("order",["0","1"],"0");
  set("measure",[...Object.keys(clocks),"first_ms"],"first_id_ms");
  el("kind").textContent=db.local?"Private measurement":"Gradia Labs   /   Two logical CPUs   /   Linux VMs";
  for(const id of ["matrix","filter","job","link","raw"])el(id).hidden=db.local;
  let g=studies.find(x=>String(x.host.job)===q.get("job"))||studies[0];
  const mode=()=>el("arm").value==="plain"?"stripe-plain":"stripe";
  const current=()=>g.results[el("arm").value];
  const result=()=>current().orders[Number(el("order").value)];
  const get=m=>g.rows.find(r=>r.mode===m&&r.repeat===Number(el("order").value));
  function view(){
    const size=el("size").value,arm=el("arm").value;
    const groups=studies.filter(x=>size==="all"||x.host.size===size);
    if(!groups.includes(g))g=groups[0];
    const scores=groups.map(x=>x.results[arm]),trials=scores.flatMap(t=>t.orders);
    const wins=scores.filter(t=>t.win).length;
    const boxes=Object.entries(clocks).map(([key,name])=>{
      const values=trials.map(t=>t.gains[key]),mid=median(values);
      const seconds=median(groups.flatMap(x=>x.results[arm].orders.map((o,i)=>{
        const row=m=>x.rows.find(t=>t.repeat===i&&t.mode===m);
        return row(o.fastest[key])[key]-row(mode())[key];
      })));
      const b=node("div",name,"score");
      b.append(node("strong",pct(mid),mid<0?"loss":""),node("small","median "+(mid>=0?"saved":"slower")),node("small",sec(Math.abs(seconds))+" s "+(seconds>=0?"less":"more")+" · "+values.filter(x=>x>0).length+"/"+trials.length+" faster"));
      return b;
    });
    const last=node("div","Strict wins","score");
    last.append(node("strong",wins+" / "+scores.length),node("small",scores.filter(x=>x.practical).length+" with ≥5% on all clocks"));
    el("scores").replaceChildren(...boxes,last);
    const matched=trials.filter(t=>t.matched).length;
    el("takeaway").textContent="Output IDs and stops matched in "+matched+" of "+trials.length+" comparisons. "+
      (arm==="best"?"Each clock uses the fastest of Plain, Draft 1 and Draft 2. Equality is checked against all three. ":
        "Draft counts matched in "+trials.filter(t=>t.work).length+" of "+trials.length+". ")+
      "Medians include misses. "+(db.local?"One local comparison.":"Each job runs twice in opposite orders."+(panel?"":" The second batch uses fresh VMs and the same prompts."));
    el("rule").textContent="The candidate must win on first token, first text and wall time in both orders. We require identical output IDs across orders, matching stop reasons, reviewed answers of 128–512 content tokens and natural termination. "+
      (arm==="best"?"All three upstream controls must match.":"Proposed and accepted draft counts must also match.")+
      " The extra 5% test applies to all six timings. These measurements include file preparation and server startup but exclude downloads and builds.";
    el("matrix").replaceChildren(...groups.map(x=>{
      const score=x.results[arm];
      const b=node("button",title(x));
      const verdict=score.win?"Strict win":!score.orders.every(o=>o.matched&&o.stable)?"IDs differ":
        !score.orders.every(o=>o.quality)?"Review miss":"No strict win";
      b.append(node("small",(panel?"":(x.host.run===runs[0]?"First":"Repeat")+" · ")+verdict));
      b.setAttribute("aria-pressed",String(x===g));
      b.onclick=()=>{g=x;view();};
      return b;
    }));
    el("task").textContent="Qwen3 "+title(g)+(db.local?"":panel?" · AVX2":g.host.run===runs[0]?" · First batch":" · Fresh VM");
    const h=g.host;
    el("job").href="https://github.com/rudycelekli/pagemoe/actions/runs/"+h.run+"/job/"+h.job;
    el("host").textContent=(panel&&!db.local?"Initial read "+h.precondition_s.toFixed(2)+" s · ":"")+h.processor+" · "+h.threads+" threads"+(db.local?" · local": " · "+(h.peak_bytes/2**30).toFixed(2)+" GiB peak / "+h.memory/2**30+" GiB limit")+".";
    el("prompt").textContent=db.prompts[h.task];
    const res=current(),miss=[];
    if(res.orders.some(o=>!o.matched||!o.stable))miss.push("token or stop differences");
    if(res.orders.some(o=>o.work===false))miss.push("draft counts");
    if(res.orders.some(o=>!o.quality))miss.push("quality or length");
    for(const [k,name] of Object.entries(clocks))if(res.orders.some(o=>o.gains[k]<=0))miss.push(name.toLowerCase());
    el("outcome").className=res.win?"pass":"";
    el("outcome").textContent=res.win?(res.practical?"Strict win with at least 5% saved on every clock.":"Strict win. Some savings were below 5%."):"Missed criteria include "+miss.join(", ")+".";
    timing();
  }
  function timing(){
    const k=el("measure").value,r=result(),best=r.fastest[k],m=mode();
    el("vs").value=best;
    el("tail").hidden=k!=="wall_ms";
    el("before").hidden=k==="first_ms";
    const modes=panel?[m,"stock1"]:[m,"plain","stock1","stock2",m==="stripe"?"stripe-plain":"stripe"];
    const lead=r.lead;
    el("lead").textContent=lead?names[m]+" led at "+lead.ahead+" of "+lead.content+" positions. "+
      (lead.from_id?"It stayed ahead from token "+lead.from_id+" through shutdown.":"It had no sustained lead through shutdown.") :
      "Different IDs or stop reasons. These replies do not support a paired token comparison.";
    const max=Math.max(...modes.map(id=>get(id)[k]));
    const rows=[],bars=[];
    for(const id of modes){
      const a=get(id),bar=node("div","","bar"),parts=node("div","","parts");
      const first=k==="first_visible_ms"?a.first_text_s*1000:a.token_ms[0];
      const segments=k==="first_ms"?[]:[["file",a.files_ms],["load",1000*a.load_s]];
      segments.push(["prompt",first]);
      if(k==="wall_ms")segments.push(["decode",a.total_ms-first],["end",a.unassigned_ms]);
      for(const [stage,ms] of segments){
        const mark=node("span","",stage);
        mark.style.width=100*ms/max+"%";
        mark.title=stage+" "+sec(ms)+" s";
        parts.append(mark);
      }
      bar.append(node("b",names[id]),parts,node("span",sec(a[k])+" s","ms"));
      bars.push(bar);
      const tr=node("tr","",id===m||id===best?"chosen":"");
      for(const text of [names[id],sec(a.first_id_ms),sec(a.first_visible_ms),sec(a.wall_ms),a.content_tokens,
        a.decode_tps.toFixed(2),sec(a.p95_gap_ms),!db.reviews[a.digest]?"Unreviewed":a.correct?"Pass":"Fail"])tr.append(node("td",text));
      rows.push(tr);
    }
    el("timing").replaceChildren(...bars);
    el("rows").replaceChildren(...rows);
    const a=get(m);
    el("detail").textContent=names[m]+" used "+saved(r.gains[k])+" time than "+names[best]+" on this clock. "+
      (k==="first_ms"?"This diagnostic excludes preparation and setup. ":"")+"The first ID arrived "+sec(a.first_ms)+" s into the request, after "+sec(a.files_ms)+" s of checks and tokenizer work and "+a.load_s.toFixed(2)+" s of setup. "+
      "Prompt length was "+a.input_ids.length+" tokens. "+
      (a.tiles.some(t=>t[1]===2)?"AVX2 panels":a.tiles[0][1]?"AVX-512 VNNI":"Compact tiles")+" · "+a.tiles.map(t=>"Q"+t[0]+"_K").join(", ")+".";
    answers();
  }
  function answers(){
    const a=get(mode()),b=get(el("vs").value),x=a.ids,y=b.ids;
    let j=0;
    while(j<x.length&&j<y.length&&x[j]===y[j])j++;
    const same=j===x.length&&j===y.length;
    const counts=r=>(r.server.draft_n_accepted||0)+" / "+(r.server.draft_n||0);
    el("parity").textContent=(same?"All "+j+" streamed IDs match. ":"First difference at token "+(j+1)+". Timing covers different replies. ")+
      "Accepted / proposed guesses · "+names[a.mode]+" "+counts(a)+" and "+names[b.mode]+" "+counts(b)+".";
    const seek=el("seek");
    seek.max=Math.max(x.length,y.length);
    seek.value=same?1:j+1;
    seek.oninput=()=>{
      const i=Number(seek.value)-1;
      const token=r=>names[r.mode]+" "+(i>=r.ids.length?"ended":"ID "+r.ids[i]+" at "+sec(r.files_ms+r.load_s*1000+r.token_ms[i])+" s");
      el("cursor").textContent="Token "+(i+1)+" · "+token(a)+" · "+token(b);
    };
    seek.oninput();
    el("answers").replaceChildren(...[a,b].map(r=>{
      const box=node("article"),rev=db.reviews[r.digest],q=r.quality;
      const detail="words" in q?q.words+" words":"Examples covering "+(q.coverage.join(", ")||"no verified cases");
      box.append(node("h3",names[r.mode]+" · "+(!rev?"Unreviewed":r.correct?"Passed":"Failed")),
        node("p",r.content_tokens+" tokens · "+r.stop+" · "+detail,"note"),
        node("pre",r.output,"words" in q?"mail":""),node("p",rev?rev.note:"Needs review."));
      return box;
    }));
    const params=new URLSearchParams({job:g.host.job});
    for(const key of ["size","arm","order","measure","vs"])params.set(key,el(key).value);
    if(panel)params.set("study","panel");
    el("link").href="?"+params;
  }
  for(const k of ["arm","size"])el(k).onchange=view;
  for(const k of ["order","measure"])el(k).onchange=timing;
  el("vs").onchange=answers;
  view();
  el("vs").disabled=panel;
  if(!panel&&["plain","stock1","stock2"].includes(q.get("vs"))){el("vs").value=q.get("vs");answers();}
  el("study").hidden=false;el("status").textContent="";
}
// Load public measurements
fetch(new URLSearchParams(location.search).get("study")==="panel"?"./panel.json":"./stripe.json").then(r=>r.json()).then(mount).catch(()=>{
  el("status").textContent="Could not open the measurements. Refresh or open the offline report.";
});
