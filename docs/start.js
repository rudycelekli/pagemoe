"use strict";
const el=id=>document.getElementById(id);
function node(tag,text="",style=""){
  const n=document.createElement(tag);
  n.textContent=text;
  n.className=style;
  return n;
}
const seconds=x=>(x/1000).toFixed(2);
const median=vs=>{
  vs.sort((a,b)=>a-b);
  return (vs[Math.floor((vs.length-1)/2)]+vs[Math.floor(vs.length/2)])/2;
};
const clocks={first_id_ms:"First token",first_text_ms:"First text",elapsed_ms:"Finish"};
const names={serial:"Draft 1 · serial",draft:"Draft 1",stripe:"Stripe",plain:"Plain",stock1:"Draft 1",first:"First request",second:"Second request"};
const options={
  fresh:{engine:"Stripe vs Draft 1",loader:"Draft 1 · overlap vs serial",combined:"Stripe vs serial Draft 1",fastest:"Stripe vs fastest control"},
  reuse:{stripe:"Stripe · second vs first",stock1:"Draft 1 · second vs first"},
  warm:{second:"Second request",first:"First request"}
};
function trajectory(a,b,candidate,baseline){
  const n=Math.min(a.ids.length,b.ids.length);
  const x=i=>1000*i/Math.max(1,Math.max(a.ids.length,b.ids.length)-1);
  const gain=a.token_ms.slice(0,n).map((t,i)=>b.offset_ms+b.token_ms[i]-a.offset_ms-t);
  const reach=Math.max(1,...gain.map(Math.abs));
  const y=v=>74-68*v/reach;
  const path=(d,cls)=>{
    const p=document.createElementNS("http://www.w3.org/2000/svg","path");
    p.setAttribute("d",d);p.setAttribute("class",cls);return p;
  };
  const tick=path("","tick");
  el("trace").replaceChildren(path("M0 74H1000","zero"),
    path(gain.map((v,i)=>(i?"L":"M")+x(i).toFixed(2)+" "+y(v).toFixed(2)).join(" "),"curve"),tick);
  const lastBehind=gain.findLastIndex(v=>v<=0);
  const status=lastBehind===-1?"led at every token":lastBehind===n-1?
    "had no lead at the last common position":"stayed ahead from token "+(lastBehind+2);
  el("lead").textContent="Above the dashed line, "+candidate+" reached the same position earlier than "+baseline+
    ". Below it, "+baseline+" led. "+candidate+" "+status+" across "+n+" shared positions. "+
    "Peak absolute gap "+seconds(reach)+" s. Move the slider to inspect a token.";
  return i=>{
    tick.setAttribute("d","M"+x(i)+" 0V148");
    if(i>=n)return "";
    if(Math.abs(gain[i])<5)return " · within 0.01 s";
    return " · "+(gain[i]>0?candidate:baseline)+" ahead by "+seconds(Math.abs(gain[i]))+" s";
  };
}
function mount(db){
  const q=new URLSearchParams(location.search);
  const localSession=db.local&&!db.studies[0].host.task;
  let view=db.local?(localSession?"warm":"fresh"):Object.hasOwn(options,q.get("view"))?q.get("view"):"fresh";
  let size=db.local?"all":["14B","32B-Q2"].includes(q.get("size"))?q.get("size"):"all";
  let selected=q.get("case");
  let pair=q.get("pair");
  let cases=[];
  el("tag").textContent=db.local?"Private measurement":"Gradia Labs   /   Two logical CPUs   /   Linux VMs";
  el("size").value=size;
  el("clock").value=Object.hasOwn(clocks,q.get("clock"))?q.get("clock"):"first_id_ms";
  el("order").value=q.get("order")==="1"?"1":"0";
  for(const id of ["raw","job","filter","link"])el(id).hidden=db.local;
  el("view").hidden=db.local&&!localSession;
  const taskName=t=>t==="runs"?"Python":"Notice";
  const model=s=>s==="14B"?"14B":"32B";
  function setup(){
    for(const button of el("view").children){
      button.hidden=localSession&&button.value==="fresh";
      button.setAttribute("aria-pressed",String(view===button.value));
      button.onclick=()=>{view=button.value;pair=null;setup();};
    }
    const choices=options[view];
    if(!Object.hasOwn(choices,pair))pair=Object.keys(choices)[0];
    el("pair").replaceChildren(...Object.entries(choices).map(([k,v])=>{
      const item=node("option",v);item.value=k;return item;
    }));
    el("pair").value=pair;
    el("orderLabel").hidden=view!=="fresh";
    render();
  }
  function build(){
    cases=[];
    for(const g of db.studies){
      const h=g.host, r=g.results;
      if((size!=="all"&&size!==h.size)||Boolean(h.task)!==(view==="fresh"))continue;
      for(const [i,task] of Object.keys(db.prompts).entries()){
        if(h.task&&h.task!==task)continue;
        const key=h.size+"-"+task;
        const title=model(h.size)+" · "+taskName(task);
        const rows=g.rows.filter(x=>x.task===task);
        let pairs;
        if(view==="fresh"){
          pairs=r[pair].pairs.map((score,j)=>{
            const by=Object.fromEntries(rows.filter(x=>x.repeat===j).map(x=>[x.arm,x]));
            return {score,by,who:pair==="loader"?"draft":"stripe"};
          });
        }else{
          const get=(mode,slot)=>rows.find(x=>x.mode===mode&&x.session.index===slot);
          if(view==="reuse"){
            pairs=[{score:r.reuse[pair][i],by:{first:get(pair,1),second:get(pair,2)},who:"second"}];
          }else{
            const slot=pair==="first"?1:2;
            pairs=[{score:r.engine.pairs[2*(slot-1)+i],by:{stripe:get("stripe",slot),stock1:get("stock1",slot)},who:"stripe"}];
          }
        }
        cases.push({key,title,task,h,pairs,r,group:g});
      }
    }
    if(!cases.some(c=>c.key===selected))selected=cases[0].key;
  }
  function render(){
    build();
    const all=cases.flatMap(c=>c.pairs);
    const n=all.length;
    const fresh=view==="fresh", same=view==="reuse";
    const wins=cases.filter(c=>fresh&&c.r[pair].win).length;
    el("subtitle").textContent=fresh?(db.local?"Local launches without cache eviction. ":
      "Each launch requests file eviction, verifies the weights and starts a new process. ")+
      (pair==="fastest"?"Compare each clock against the fastest of Plain and both Draft 1 settings.":
       pair==="combined"?"Both the loader and the inference engine change.":
       pair==="loader"?"The same llama.cpp executable reads and hashes weights sequentially or overlaps the work.":
       "Both use the same pipelined loader, one draft token and a new server."):
      same?"Same model and prompt, different positions in separate two-request sessions. This isolates the user experience of reusing a server.":"Compare Stripe with llama.cpp Draft 1 at the same position in a two-request session.";
    const boxes=Object.entries(clocks).map(([k,v])=>{
      const gs=all.map(x=>x.score.gains[k]);
      const delta=median(all.map(({score,by,who})=>by[score.fastest[k]][k]-by[who][k]));
      const m=median(gs);
      const box=node("div",v,"score");
      box.append(node("strong",(100*Math.abs(m)).toFixed(1)+"%",m<0?"loss":""),
         node("small","median "+(m<0?"slower":"saved")),
         node("small",seconds(Math.abs(delta))+" s "+(delta<0?"more":"less")+" · "+gs.filter(x=>x>0).length+"/"+n+" faster"));
      return box;
    });
    const last=node("div","Identical replies","score");
    last.append(node("strong",all.filter(x=>x.score.matched).length+" / "+n),
        node("small","IDs and stops"),node("small",all.filter(x=>x.score.quality).length+"/"+n+" meet content rules"));
    el("scores").replaceChildren(...boxes,last);
    const studies=[...new Set(cases.map(c=>c.r))];
    el("focus").textContent=fresh?wins+" of "+cases.length+" jobs passed every speed, identity and quality check in both orders.":
      same?"The first request pays for model verification and startup. Both prompts are processed independently.":
      studies.filter(r=>r.engine.win).length+" of "+studies.length+" models passed the full session test across both positions and both prompts.";
    el("sample").textContent=fresh?
      (db.local?"One local job. ":all.filter(x=>x.score.storage).length+" of "+n+" comparisons met the storage-read threshold. ")+
      (pair==="loader"?all.filter(x=>x.score.gains.verify_ms>0).length+" of "+n+" file checks were faster. ":"")+"Every order counts, including losses.":
      "One precheck preceded each study. Each process verified the full model again. Finish excludes shutdown here. Session totals include it.";
    el("rule").textContent=fresh?"A job needs faster first ID, first text and full wall time in both orders. Require stable answers across orders, matched draft counts for drafting methods, natural stops, passing review and 128–512 content tokens. The storage check requires Linux read counters to reach 95% of file size for each compared launch. It cannot establish physical drive state.":
      "For a session win Stripe must lead Draft 1 on all three clocks in both positions, improve both session totals, preserve IDs and stops across methods and positions, match draft counts between methods and pass content review at 128–512 tokens. Comparing one method with itself shows the value of process reuse.";
    el("matrix").replaceChildren(...cases.map(c=>{
      const b=node("button",c.title);
      b.setAttribute("aria-pressed",String(c.key===selected));
      b.append(node("small",!c.pairs.every(x=>x.score.matched)?"IDs or stops differ":
        !c.pairs.every(x=>x.score.quality)?"Content miss":fresh?(c.r[pair].win?"Strict win":"No strict win"):"Content passed"));
      b.onclick=()=>{selected=c.key;render();};
      return b;
    }));
    detail();
  }
  function detail(){
    const c=cases.find(x=>x.key===selected),h=c.h,fresh=view==="fresh",k=el("clock").value;
    const {by,who,score}=c.pairs[fresh?Number(el("order").value):0];
    const best=score.fastest[k],a=by[who],b=by[best];
    const baseline=names[best],candidate=names[who];
    el("job").href="https://github.com/rudycelekli/pagemoe/actions/runs/"+h.run+"/job/"+h.job;
    el("task").textContent="Qwen3 "+c.title;
    el("host").textContent=h.processor+" · "+h.threads+" threads"+(db.local?"":" · "+(h.peak_bytes/2**30).toFixed(2)+" GiB charged to container / "+h.memory/2**30+" GiB cap · "+(Math.max(...c.group.rows.map(r=>r.peak_rss_bytes))/2**30).toFixed(2)+" GiB peak server RSS. File cache can be charged outside the container.");
    el("outcome").className=a[k]<b[k]?"pass":"";
    el("outcome").textContent=candidate+" took "+seconds(a[k])+" s vs "+seconds(b[k])+" s for "+baseline+". "+
        (score.matched?"":"Some answers differ. ")+(score.work?"":"Draft counts differ. ")+(score.quality?"":"Content checks failed.");
    el("prompt").textContent=db.prompts[c.task];
    const labels=[who,best,...Object.keys(by).filter(t=>t!==who&&t!==best)];
    const bars=[],rows=[],max=Math.max(...labels.map(t=>by[t][k]));
    el("tail").hidden=k!=="elapsed_ms";
    el("flabel").textContent=fresh?"Verification":"Files + tokenizer";
    el("stage").textContent=fresh?"Verify":"Files";
    for(const name of labels){
      const x=by[name],file=fresh?x.verify_ms:x.files_ms;
      const first=k==="first_text_ms"?x.first_text_ms:x.first_id_ms;
      const phases=[["file",file],["load",x.offset_ms-file],["prompt",first-x.offset_ms]];
      if(k==="elapsed_ms")phases.push(["decode",x.elapsed_ms-first]);
      const bar=node("div","","bar"),parts=node("div","","parts");
      for(const [cls,value] of phases){
        const mark=node("span","",cls);
        mark.style.width=100*value/max+"%";
        mark.title=seconds(value)+" s";
        parts.append(mark);
      }
      bar.append(node("b",names[name]),parts,node("span",seconds(x[k])+" s","ms"));
      bars.push(bar);
      const tr=node("tr","",name===who||name===best?"chosen":"");
      for(const value of [names[name],seconds(file),seconds(x.offset_ms-file),seconds(x.first_id_ms),seconds(x.first_text_ms),
        seconds(x.elapsed_ms),x.decode_tps.toFixed(2),seconds(x.p95_gap_ms),x.read_bytes==null?"—":(x.read_bytes/2**30).toFixed(2)+" GiB"]){
        tr.append(node("td",value));
      }
      rows.push(tr);
    }
    el("bars").replaceChildren(...bars);el("rows").replaceChildren(...rows);
    const file=x=>fresh?x.verify_ms:x.files_ms;
    const first=x=>k==="first_text_ms"?x.first_text_ms:x.first_id_ms;
    const parts=[[fresh?"verification":"files and tokenizer",file],["other setup",x=>x.offset_ms-file(x)],
      ["request to first output",x=>first(x)-x.offset_ms]];
    if(k==="elapsed_ms")parts.push(["remaining time",x=>x.elapsed_ms-first(x)]);
    const diff=ms=>Math.abs(ms)<5?"<0.01 s difference":seconds(Math.abs(ms))+" s "+(ms<0?"more":"less");
    el("difference").textContent="Time for "+candidate+" relative to "+baseline+" · "+diff(b[k]-a[k])+" overall. "+
      parts.map(([name,f])=>name+" "+diff(f(b)-f(a))).join(" · ")+".";
    el("detail").textContent="Times in seconds. *Setup covers the remaining time before sending the request. "+
       (fresh?"Finish includes server shutdown and parsing. Storage reads come from Linux counters during verification.":
        "Initial precheck "+seconds(h.precheck_ms)+" s. Two-prompt totals with shutdown · "+candidate+" "+seconds(a.session_wall_ms)+" s and "+baseline+" "+seconds(b.session_wall_ms)+" s.");
    let j=0;
    while(j<a.ids.length&&j<b.ids.length&&a.ids[j]===b.ids[j])j++;
    const counts=r=>(r.server.draft_n_accepted||0)+" / "+(r.server.draft_n||0);
    el("match").textContent=(j===a.ids.length&&j===b.ids.length?"All "+j+" streamed IDs match. ":"First difference at ID "+(j+1)+". ")+
      "Accepted / proposed guesses · "+candidate+" "+counts(a)+" and "+baseline+" "+counts(b)+".";
    const move=trajectory(a,b,candidate,baseline);
    if(fresh&&pair==="fastest"){
      el("lead").textContent+=" This chart compares against "+baseline+" for the selected clock. "+
        (!score.matched?"The controls disagree on output.":score.lead_from?
          "Stripe beat all three controls at every content position from token "+score.lead_from+" onward.":
          "At least one control reached the last content token as early as Stripe.");
    }
    const seek=el("seek");
    seek.max=Math.max(a.ids.length,b.ids.length);
    seek.value=j===Number(seek.max)?1:j+1;
    seek.oninput=()=>{
      const i=Number(seek.value)-1;
      const point=(name,r)=>name+" "+(i>=r.ids.length?"ended":"ID "+r.ids[i]+" at "+seconds(r.offset_ms+r.token_ms[i])+" s");
      el("cursor").textContent="Token "+(i+1)+" · "+point(candidate,a)+" · "+point(baseline,b)+move(i);
    };
    seek.oninput();
    el("answers").replaceChildren(...[who,best].map(name=>{
      const x=by[name],rev=db.reviews[x.digest],article=node("article");
      article.append(node("h3",names[name]+" · "+(!rev?"Unreviewed":x.correct?"Review passed":"Review failed")),
        node("p",x.content_tokens+" content tokens · "+x.stop+" · "+(c.task==="repair"?x.quality.words+" words":x.quality.examples.length+" examples verified"),"note"),
        node("pre",x.output,c.task==="repair"?"mail":""),node("p",rev?rev.note:"No matching review."));
      return article;
    }));
    el("link").href="?"+new URLSearchParams({view,pair,size,case:selected,order:el("order").value,clock:k});
  }
  el("pair").onchange=()=>{pair=el("pair").value;render();};
  el("size").onchange=()=>{size=el("size").value;render();};
  el("clock").onchange=el("order").onchange=detail;
  setup();
  el("study").hidden=false;
  el("status").textContent="";
}
fetch("./start.json").then(r=>r.json()).then(mount).catch(()=>{
  el("status").textContent="Could not load the study. Refresh or open the offline report.";
});
