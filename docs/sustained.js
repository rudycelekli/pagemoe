"use strict";
const el = id => document.getElementById(id);
const names = {
  guard:"4B · Guard · 6 GiB", long:"4B · Guard · native Mac", visit:"Long visitor guide",
  guarded:"Guarded lookup", repairs:"4B · Correction transfer · 6 GiB", limited:"4B · Adaptive drafting · 6 GiB",
  replicate:"32B · Wider lookup · Linux", large:"32B · Adaptive drafting · Linux", native:"4B · Native · Mac", laptop:"4B · GGUF · Mac",
  visitor:"Visitor notice", meeting:"Meeting notes", single:"One-off edits", memo:"Memo edits",
  code:"Python function", guide:"Memory guide",
  plain:"Plain greedy", ngram:"Lookup + draft", stock2:"Draft 2", stock5:"Draft 5", stock12:"Draft 12",
  lookup24:"Lookup 24", lookup48:"Lookup 48", lookup:"Native lookup", align:"Alignment only",
  repair:"Correction transfer", adaptive:"Adaptive draft", splice:"Splice", deferred:"Deferred replay"
};
function node(tag,text) {
  const e=document.createElement(tag);
  if(text!==undefined)e.textContent=text;
  return e;
}
function options(id,keys) {
  el(id).replaceChildren(...keys.map(key=>{
    const opt=node("option",names[key]||["Forward","Reverse"][key]);
    opt.value=String(key);
    return opt;
  }));
  el(id).value=String(keys[0]);
}
const secs = v => v==null?"—":v<1000?v.toFixed(1)+" ms":(v/1000).toFixed(2)+" s";
function show(value,key) {
  if(value==null)return "—";
  if(key.endsWith("_bytes"))return (value/2**30).toFixed(2)+" GiB";
  if(key==="decode_tps")return value.toFixed(2)+" t/s";
  return secs(value);
}
function graph(selected,other){
  const rows=other && selected!==other?[other,selected]:[selected];
  const max=Math.max(...rows.map(r=>r.total_ms));
  const top=Math.max(...rows.map(r=>r.ids.length));
  el("plot").replaceChildren(...rows.map(r=>{
    const path=document.createElementNS("http://www.w3.org/2000/svg","path");
    const d=r.token_ms.map((ms,i)=>"H"+(800*ms/max).toFixed(2)+"V"+(158-155*(i+1)/top).toFixed(2)).join("");
    path.setAttribute("d","M0 158"+d+"H"+800*r.total_ms/max);
    path.setAttribute("stroke",r===selected?"#006b51":"#bd621d");
    path.setAttribute("stroke-width","2");
    path.setAttribute("vector-effect","non-scaling-stroke");
    path.setAttribute("fill","none");
    return path;
  }));
  el("axis").textContent=top+" IDs · "+secs(max);
  el("selected").textContent=names[selected.mode];
  el("control").hidden=rows.length===1;
  el("control").textContent=rows.length>1?names[other.mode]:"";
}
function details(r, other, data){
  el("current").textContent=names[r.mode];
  el("stop").textContent=r.content_tokens+" content IDs · "+r.stop.toUpperCase();
  const values=[["Full request",secs(r.total_ms)],["First token",secs(r.first_ms)],
    ["Decode",show(r.decode_tps,"decode_tps")],["Longest pause",secs(r.max_gap_ms)],["Setup",secs(r.load_s*1000)]];
  el("summary").replaceChildren(...values.map(([k,v])=>{
    const group=node("div");
    group.append(node("small",k),node("b",v));
    return group;
  }));
  graph(r,other);
  el("check").textContent=[r.eligible?"Length and EOS passed":"Outside length or EOS gate",
    r.task_check?"Task screen passed":"Task screen failed",
    other && other!==r?(r.ids.join()===other.ids.join()?"Matching IDs in chart":"Different IDs in chart"):""].filter(Boolean).join(" · ");
  const t=r.trace;
  let trace=[];
  if(r.server?.draft_n)trace.push(r.server.draft_n_accepted+" of "+r.server.draft_n+" guesses accepted");
  if(r.lookup)trace.push(r.lookup.passes+" verification passes",r.lookup.accepted+" accepted guesses");
  if(r.bound)trace.push(r.bound.baseline_calls+" → "+r.bound.calls+" calls",
    r.bound.baseline_positions+" → "+r.bound.positions+" positions vs replayed lookup");
  if(r.mode!=="guarded"&&r.edits?.length)trace.push(t.changes+" transferred substitutions proposed");
  if(r.rounds.length)trace.push(r.rounds.length+" draft rounds",t.mixed+" mixed rounds",
    t.lookup+" copy-only rounds",t.copied_accepted+" copied IDs accepted",t.replayed+" positions replayed");
  el("trace").textContent=trace.join(" · ");
  el("prompt").textContent=data.prompts[r.task];
  el("answer").textContent=r.output;
  el("review").textContent=data.reviews[r.digest]?.note||"";
  el("tokens").textContent=r.ids.map((id,i)=>id+" @ "+r.token_ms[i].toFixed(1)+" ms").join("   ");
}
function init(data) {
  let study, mode;
  options("study",data.studies.map(s=>s.name));
  function selectStudy(){
    study=data.studies.find(s=>s.name===el("study").value);
    options("task",Object.keys(study.results));
    const h=study.host;
    const machine=h.memory_limit?"2 CPU quota · 6 GiB · swap disabled":
      h.system==="Darwin"?"Mac · 24 GiB · variable load":"Linux · "+(h.ram/2**30).toFixed(1)+" GiB";
    el("hardware").textContent=[machine,study.threads?study.threads+" threads · GGUF":"MLX weights · native verifier",
      study.rows.length+" / "+study.planned+" replies"].join(" · ");
    selectTask();
  }
  function selectTask(){
    options("repeat",study.results[el("task").value].rounds.map((_,i)=>i));
    mode=study.candidate;
    render();
  }
  function render(){
    const task=el("task").value, repeat=Number(el("repeat").value), metric=el("metric").value;
    const result=study.results[task], trial=result.rounds[repeat];
    const rows=study.rows.filter(r=>r.task===task && r.repeat===repeat);
    const challenger=study.candidate;
    const baseline=rows.find(r=>r.mode===trial.fastest);
    const verdict=el("verdict");
    verdict.className=result.repeatable_win?"win":"";
    if(trial.missing.length){
      verdict.textContent="Incomplete comparison · "+trial.missing.length+" missing in this run. No win claimed.";
    }else{
      const issues=[!trial.exact&&"different token IDs",!trial.screen&&"answer gate failed",!trial.review&&"review gate open"].filter(Boolean);
      const conclusion=result.repeatable_win?"Faster in both runs":result.rounds.length===1?"Single run only":"No repeatable win";
      const delta=(1-1/trial.ratio)*100;
      if(issues.length)verdict.textContent="No strict comparison · "+issues.join(", ")+". Times below describe each actual response.";
      else verdict.textContent=conclusion+" · "+names[challenger]+" took "+Math.abs(delta).toFixed(1)+"% "+
        (delta>0?"less":"more")+" request time than "+names[baseline.mode]+" in this run.";
    }
    const value=r=>metric==="cold"?r.total_ms+r.load_s*1000:r[metric];
    const max=Math.max(...rows.map(r=>value(r)||0),1e-9);
    const direction=metric==="decode_tps"?-1:1;
    const sortKey=r=>value(r)==null?Infinity:value(r)*direction;
    rows.sort((a,b)=>sortKey(a)-sortKey(b));
    const selected=rows.find(r=>r.mode===mode)||rows[0];
    el("status").textContent=rows.length?(direction===1?"Lower is better. ":"Higher is better. ")+
      "Select a row to inspect its reply. A dash means the metric was unavailable.":"No records for this run.";
    el("bars").replaceChildren(...rows.map(r=>{
      const button=node("button"), track=node("i"), fill=node("span");
      button.setAttribute("aria-pressed",String(r===selected));
      fill.style.width=(100*(value(r)||0)/max)+"%";
      track.append(fill);
      button.append(node("span",names[r.mode]),track,node("b",show(value(r),metric)));
      button.onclick=()=>{mode=r.mode;render();el("bars").children[rows.indexOf(r)].focus()};
      return button;
    }));
    el("card").hidden=!selected;
    if(selected)details(selected,selected===baseline?rows.find(r=>r.mode===challenger):baseline,data);
  }
  el("study").onchange=selectStudy;
  el("task").onchange=selectTask;
  el("repeat").onchange=el("metric").onchange=render;
  selectStudy();
}
fetch("./sustained.json").then(r=>{if(!r.ok)throw Error();return r.json()}).then(init).catch(()=>{
  el("verdict").textContent="Could not load the records. Open the JSON download or reload this page.";
});
function simulation(data){
  let mask="11111111";
  function rows(){
    return data.tasks[el("document").value].rows.filter(r=>r.width===Number(el("width").value));
  }
  const difference=r=>r.align[0]-r.repair[0];
  function draw(){
    const pool=rows(), r=pool.find(x=>x.mask===mask);
    const words=el("document").value==="visitor"?["west","east"]:["Friday","Monday"];
    el("switches").replaceChildren(...Array.from(mask,(bit,i)=>{
      const button=node("button",(i+1)+" "+words[Number(bit)]);
      button.setAttribute("aria-pressed",String(bit==="1"));
      button.onclick=()=>{
        mask=mask.slice(0,i)+(bit==="1"?"0":"1")+mask.slice(i+1);
        draw();
        el("switches").children[i].focus();
      };
      return button;
    }));
    const d=difference(r);
    el("effect").textContent="Alignment "+r.align[0]+" → transfer "+r.repair[0]+" passes · "+
      (d===0?"tie":Math.abs(d)+(d>0?" saved":" extra"));
    el("positions").textContent=r.align[1]+" → "+r.repair[1]+" positions processed after prefill.";
    const better=pool.filter(x=>difference(x)>0).length, worse=pool.filter(x=>difference(x)<0).length;
    el("population").textContent="All "+pool.length+" patterns · "+better+" fewer passes · "+
      (pool.length-better-worse)+" tied · "+worse+" more";
  }
  el("document").onchange=el("width").onchange=draw;
  el("all").onclick=()=>{mask="11111111";draw()};
  el("exception").onclick=()=>{mask=rows().sort((a,b)=>difference(a)-difference(b))[0].mask;draw()};
  draw();
}
fetch("./scope.json").then(r=>r.json()).then(simulation).catch(()=>{
  el("effect").textContent="Replay data unavailable.";
});
