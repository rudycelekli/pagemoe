"use strict";
const $=id=>document.getElementById(id);
const names={"4B":"4B · Q4_K_M","32B":"32B · Q4_K_M",stock1:"Draft 1",screen:"Screen","follow":"14B · Screen",first:"First VM",repeat:"Repeat VM",pulse:"PageMoE Pulse",adaptive:"Prior adaptive",plain:"Plain greedy",stock2:"Draft 2",stock5:"Draft 5",
  code:"Python",writing:"Customer email","32B-Q2":"32B · Q2_K","14B":"14B · Q4_K_M"};
const unit=(r,m)=>m==="start"?r.load_s*1000+r.total_ms:r[m];
const seconds=ms=>(ms/1000).toFixed(2)+" s";
const format=(v,m)=>m==="peak_rss_bytes"?(v/2**30).toFixed(2)+" GiB":m==="decode_tps"?v.toFixed(2)+" t/s":seconds(v);
function make(tag,text){
  const n=document.createElement(tag);
  if(text!==undefined)n.textContent=text;
  return n;
}
function mount(data){
  const params=new URLSearchParams(location.search);
  let size=["follow","32B-Q2"].includes(params.get("size"))?params.get("size"):"14B";
  let task=params.get("task")==="code"?"code":"writing",selected="pulse";
  let replication=params.get("run")==="repeat";
  const local=data.local===true;
  if(local){
    const h=data.studies[0].host;
    task=h.task;size=h.size;
    $("models").textContent=names[size];
    $("tasks").textContent=names[task];
    $("dataset").textContent="Gradia Labs / Local replication";
    $("job").hidden=true;
    $("raw").hidden=true;
    $("share").hidden=true;
    if(data.studies[0].rows.some(r=>!r.peak_rss_bytes))$("rss").remove();
  }
  const study=()=>local?data.studies[0]:data.studies.find(s=>(s.candidate==="screen"?"follow":s.host.size)===size&&s.host.task===task&&!!s.replication===replication);
  function pick(id,keys,selectedKey,set){
    $(id).replaceChildren(...keys.map((key,i)=>{
      const b=make("button",names[key]);
      b.setAttribute("aria-pressed",String(selectedKey===key));
      b.onclick=()=>{set(key);reset();$(id).children[i].focus()};
      return b;
    }));
  }
  function reset(){
    const rerun=!local&&size==="follow"&&task==="writing"&&data.studies.some(s=>s.replication);
    if(!rerun)replication=false;
    $("runs").hidden=!rerun;
    if(rerun)pick("runs",["first","repeat"],replication?"repeat":"first",k=>replication=k==="repeat");
    selected=study().candidate;
    $("repeat").value="0";
    if(!local)pick("models",["14B","32B-Q2","follow"],size,k=>size=k);
    if(!local)pick("tasks",["code","writing"],task,k=>task=k);
    const s=study(), h=s.host, v=s.result;
    const time=mode=>s.rows.filter(r=>r.mode===mode).map(r=>seconds(r.total_ms)).join(" and ");
    const different=v.reps.some(r=>!r.exact)||!v.stable;
    const failed=v.reps.some(r=>!r.quality);
    const pending=local&&s.rows.some(r=>data.reviews[r.digest].pass===undefined);
    $("badge").textContent=v.win?"Faster with matching tokens":failed&&pending?"Review required":failed?"Answer or length check failed":different?"Different outputs":"No repeatable speed win";
    $("badge").className="cap"+(v.win?" win":"");
    $("headline").textContent=names[s.candidate]+" finished in "+time(s.candidate)+".";
    $("inspect-title").textContent=s.candidate==="pulse"?"Inside the Pulse controller":"Inside the Screen follow-up";
    $("legend").textContent=s.candidate==="pulse"?
      "Each bar shows a decision. Taller bars mean more guesses. A gray mark means the target worked alone. Select any step to see the timing estimate.":
      "Screen asks for one draft candidate at every step. A green bar means it was offered to the target. A gray mark means the controller discarded it before verification. Separate follow-up on the same prompts.";
    const refs=v.reps.map((r,i)=>names[r.best]+" at "+seconds(s.rows.find(x=>x.repeat===i&&x.mode===r.best).total_ms));
    $("verdict").textContent=(local?"Fastest local control — ":"Fastest unmodified llama.cpp runs — ")+refs.join(" and ")+". "+
      (different?"Token IDs differed, so times alone cannot establish a speed win.":failed?"Read the answer checks below.":names[s.candidate]+" matched plain and the fastest speculative control on every token in both orders.");
    const change=key=>v.reps.map(r=>{
      const d=100*(1/r[key]-1);
      return (d>0?"+":"")+d.toFixed(1)+"%";
    }).join(" / ");
    $("versus").textContent=(!different&&!failed)?"Reply time vs plain "+change("vs_plain")+" · vs fastest tested draft "+change("vs_spec"):"";
    $("machine").textContent=local?
      "Local recording · "+h.system+" · "+h.arch+" · "+h.threads+" threads · "+(h.ram/2**30).toFixed(1)+" GiB host RAM · hardware self-reported":
      "Linux VM · "+h.processor.replace(/ \d+-Core Processor$/,"")+" · 4 CPU quota · "+(h.memory/2**30)+" GiB limit · no swap · offline inference";
    if(rerun){
      const other=data.studies.find(x=>x.candidate==="screen"&&x.host.task==="writing"&&!!x.replication!==replication);
      $("verdict").textContent+=" The other VM "+(other.result.win?"passed":"did not pass")+" the full speed and quality check.";
      const later=[s,other].every(x=>x.rows.filter(r=>r.mode==="screen").every(r=>
        r.first_ms>x.rows.find(b=>b.repeat===r.repeat&&b.mode==="plain").first_ms));
      if(later)$("verdict").textContent+=" Screen took longer to deliver the first token than plain on both VMs.";
    }
    $("prompt").textContent=data.prompts[task];
    $("share").href="https://rudycelekli.github.io/pagemoe/pulse.html?size="+size+"&task="+task+(replication?"&run=repeat":"");
    if(!local)$("job").href="https://github.com/rudycelekli/pagemoe/actions/runs/"+h.run+"/job/"+h.job;
    render();
    inspect();
  }
  function render(){
    const s=study(), metric=$("metric").value;
    const values=m=>s.rows.filter(r=>r.mode===m).map(r=>unit(r,metric));
    const avg=m=>values(m).reduce((a,b)=>a+b,0)/2;
    const max=Math.max(...s.rows.map(r=>unit(r,metric)));
    const dir=metric==="decode_tps"?-1:1;
    const modes=Array.from(new Set(s.rows.map(r=>r.mode))).sort((a,b)=>dir*(avg(a)-avg(b)));
    const head=make("div");
    head.className="row head";
    head.append(make("b","Method"),make("i"),make("span","Forward"),make("span","Reverse"));
    $("chart").replaceChildren(head,...modes.map((m,i)=>{
      const b=make("button"), track=make("i"), v=values(m);
      b.className="row";
      b.setAttribute("aria-pressed",String(m===selected));
      for(const value of v){
        const bar=make("em");
        bar.style.width=100*value/max+"%";
        track.append(bar);
      }
      b.append(make("b",names[m]),track,...v.map(n=>{
        const span=make("span",format(n,metric));span.className="metric";return span;
      }));
      b.onclick=()=>{selected=m;render();answers();$("chart").children[i+1].focus()};
      return b;
    }));
    $("reading").textContent=(dir===1?"Lower":"Higher")+" is better. Select a method to inspect its answer. "+
      (metric==="peak_rss_bytes"?"Peak server RSS excludes the client and can include mapped file pages.":"The verdict uses full reply time and answer checks.");
  }
  function answers(){
    const s=study(), rep=Number($("repeat").value);
    const row=mode=>s.rows.find(r=>r.mode===mode&&r.repeat===rep);
    const pair=[row(selected),row(selected==="plain"?s.candidate:"plain")];
    let n=0;
    const [a,b]=pair.map(r=>r.ids);
    while(n<a.length&&a[n]===b[n])n++;
    $("parity").textContent=n===a.length&&n===b.length?"Identical token IDs for this pair.":"First token difference at position "+(n+1)+".";
    $("responses").replaceChildren(...pair.map(r=>{
      const article=make("article"), pre=make("pre",r.output);
      pre.className=task==="writing"?"mail":"";
      pre.tabIndex=0;
      const review=data.reviews[r.digest];
      const note=make("p",(review.pass===undefined?"Unreviewed. ":r.correct?"Passed. ":"Failed. ")+review.note);
      note.className=r.correct?"note":"note warn";
      const description=r.code?r.code.correct+" / "+r.code.examples+" examples matched":r.words+" words";
      article.append(make("h3",names[r.mode]),make("small",r.content_tokens+" tokens · "+description),pre,note);
      return article;
    }));
  }
  function inspect(){
    const r=study().rows.find(r=>r.mode===study().candidate&&r.repeat===Number($("repeat").value));
    const screening=r.mode==="screen";
    const events=screening?r.screen.map(e=>[e[0],e[1],e[2],e[5]]):r.pulse,seek=$("seek");
    $("calls").textContent=names[r.mode]+" ran "+r.audit.plain_calls+" of "+events.length+" steps without submitting a draft. The verifier received "+(r.server.draft_n||0)+" tokens and the target accepted "+(r.server.draft_n_accepted||0)+".";
    if(r.audit.unemitted_tail)$("calls").textContent+=" The final verification block contained "+r.audit.unemitted_tail+(r.audit.unemitted_tail===1?" extra prediction":" extra predictions")+" after the end marker, excluded from output.";
    $("movement").replaceChildren(...events.map(e=>{
      const bar=make("i");
      bar.style.height=(e[3]?e[3]*(screening?90:24):5)+"%";
      bar.className=e[3]?"":"zero";
      return bar;
    }));
    seek.max=String(events.length-1);
    seek.value=String(Math.max(0,events.findIndex(e=>e[3]>0)));
    let last=-1;
    function move(){
      const i=Number(seek.value), [pos,debt,us,k]=events[i];
      if(last>=0)$("movement").children[last].classList.remove("here");
      $("movement").children[i].classList.add("here");
      last=i;
      if(screening){
        const [, , ,confidence,threshold,issued]=r.screen[i];
        $("step").textContent="Step "+(i+1)+" · "+(pos-events[0][0]+1)+" tokens emitted · confidence "+(confidence/1e4).toFixed(1)+"% · threshold "+(threshold/1e4).toFixed(1)+"%";
        $("explain").textContent=issued?"Confidence cleared the threshold. The target checked the guess.":"Confidence fell below the threshold. Only the target’s prediction counted.";
        return;
      }
      const state=r.audit.states[i];
      const reasons={
        calibrate:"Time the target on its own to measure the cost of a single step.",
        refresh:"Refresh the single-step estimate after a run of drafts.",
        probe:"Try two guesses to measure verification cost and agreement.",
        draft:"The estimated time per token clears the 2% savings threshold.",
        price:"No draft width clears both thresholds, even with free catch-up.",
        debt:"A draft would look worthwhile if the small model were caught up. Replaying pending inputs changes that decision.",
        retry:"Try one guess to check whether conditions have changed."
      };
      $("explain").textContent=reasons[state.reason]+(state.allowance_us===null?"":" Estimated catch-up cost "+
        (state.replay_us/1000).toFixed(1)+" ms. "+(state.allowance_us>=0?"Break-even budget "+(state.allowance_us/1000).toFixed(1)+" ms.":""));
      $("step").textContent="Step "+(i+1)+" · "+(pos-events[0][0]+1)+" tokens emitted · "+
        (i?"previous step "+(us/1000).toFixed(1)+" ms":"first step")+" · "+debt+" pending draft inputs · "+(k?"guess "+k:"target only");
    }
    const states=r.audit.states||[],vetoes=states.filter(s=>s.reason==="debt").length;
    $("intervention").hidden=!vetoes;
    if(vetoes){
      const price=$("price");
      price.oninput=()=>{
        const pct=Number(price.value);
        const changed=s=>s.reason==="debt"&&s.affordable_pct>=pct;
        const count=states.filter(changed).length;
        $("changed").textContent=pct+"% of estimated cost · "+count+" of "+vetoes+" decisions blocked by catch-up would allow a draft.";
        $("jump").hidden=count===0;
        $("jump").onclick=()=>{
          seek.value=String(states.findIndex(changed));
          move();
          seek.focus();
        };
      };
      price.oninput();
    }
    seek.oninput=move;
    move();
    answers();
  }
  $("repeat").onchange=inspect;
  $("metric").onchange=render;
  reset();
  $("status").textContent="";
  $("results").hidden=false;
}
fetch("./pulse.json").then(r=>{if(!r.ok)throw Error("missing study");return r.json()}).then(mount)
  .catch(()=>{$("status").textContent="Unable to load the study. Reload the page or open the raw records below."});
