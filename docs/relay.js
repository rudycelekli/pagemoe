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
const names={relay:"Relay",plain:"Plain",stock1:"Draft 1",stock2:"Draft 2",lookup24:"Lookup 24",
  stripe:"Stripe",bulk:"Bulk",fixed:"Fixed 32",persist:"Persist"};
const clocks={first_id_ms:"First token",first_text_ms:"First text",wall_ms:"Completion",
  early_ms:"Longest early pause",id16_ms:"Token 16",max_gap_ms:"Longest pause",p95_gap_ms:"p95 pause"};
const criteria={bulk:"early_ms",fixed:"early_ms",stripe:"first_id_ms",persist:"wall_ms"};
const tasks={gaps:"Python",museum:"Museum guide",trail:"Trail guide"};
const options={
  panel:{best:"Fastest per clock",stock1:"Draft 1",stripe:"Stripe",plain:"Plain",stock2:"Draft 2",lookup24:"Lookup 24"},
  components:{bulk:"One large batch",fixed:"Fixed 32",stripe:"Eager Stripe",persist:"No retirement"}
};
const descriptions={
  best:"Use the fastest of four unmodified llama.cpp settings for each clock and order. Require the same IDs and stops against all four.",
  plain:"Additional comparison with unmodified llama.cpp using the target alone.",
  stock2:"Additional comparison with unmodified llama.cpp and two draft tokens.",
  lookup24:"Additional comparison with unmodified llama.cpp prompt lookup at width 24.",
  stock1:"Compare to unmodified llama.cpp using the same target and a single draft token.",
  stripe:"Stripe processes the entire draft prompt before the first token.",
  bulk:"Bulk waits three target steps and then processes the whole draft backlog in one batch.",
  fixed:"Fixed follows the same schedule with up to 32 positions in every slice.",
  persist:"Persist keeps proposing until the end, even when paired steps run slowly."
};
function mount(db){
  const q=new URLSearchParams(location.search);
  let view=!db.local&&q.get("view")==="components"?"components":"panel";
  let pair=q.get("pair"),selected=q.get("case");
  let groups=[];
  const pick=(id,o,v)=>{
    el(id).replaceChildren(...Object.entries(o).map(([k,title])=>{
      const n=node("option",title);n.value=k;return n;
    }));
    el(id).value=Object.hasOwn(o,v)?v:Object.keys(o)[0];
  };
  for(const id of ["view","filter","raw","job","link"])el(id).hidden=db.local;
  el("tag").textContent=db.local?"Private CPU measurement":"Gradia Labs   /   Qwen3   /   Linux VMs · two logical CPUs";
  el("size").value=!db.local&&["14B","32B-Q2"].includes(q.get("size"))?q.get("size"):"all";
  el("order").value=q.get("order")==="1"?"1":"0";
  const sizeOf=h=>h.size==="14B"?"14B":"32B";
  const key=h=>h.size+"-"+h.task;
  const rule=()=>view==="panel"?null:criteria[pair];
  const setup=clock=>{
    for(const b of el("view").children){
      b.setAttribute("aria-pressed",String(view===b.value));
      b.onclick=()=>{view=b.value;pair=null;setup();};
    }
    pick("pair",options[view],pair);
    pair=el("pair").value;
    pick("clock",clocks,clock||rule());
    render();
  };
  function render(){
    const size=el("size").value;
    groups=db.studies.filter(({host:h})=>(size==="all"||h.size===size)&&
      (view==="components")===(h.task==="trail"));
    if(!groups.some(g=>key(g.host)===selected))selected=key(groups[0].host);
    const results=groups.map(g=>g.results[pair]),scores=results.flatMap(x=>x.pairs);
    const needed=rule();
    el("subtitle").textContent=descriptions[pair];
    const cards=["first_id_ms","wall_ms","early_ms"].map(k=>{
      const card=node("div",clocks[k],"score");
      const vs=scores.map(x=>x.gains[k]).filter(Number.isFinite);
      const m=vs.length?median(vs):null;
      card.append(node("strong",m===null?"—":(100*m).toFixed(1)+"%",m<0?"loss":""),
        node("small","median savings"),node("small",vs.filter(x=>x>0).length+" / "+vs.length+" faster"));
      return card;
    });
    const matches=node("div","Identical answers","score");
    matches.append(node("strong",scores.filter(x=>x.matched).length+" / "+scores.length),
      node("small","IDs and stops"),node("small",scores.filter(x=>x.quality).length+" / "+scores.length+" pass content"));
    el("scores").replaceChildren(...cards,matches);
    el("focus").textContent=results.filter(x=>x.win).length+" of "+results.length+" jobs passed "+
      (needed?"the "+clocks[needed].toLowerCase()+" test":"all three timing tests")+" with stable answers and passing reviews in both orders.";
    const tests=[
      ...(needed?[needed]:["first_id_ms","first_text_ms","wall_ms"]).map(k=>
        [clocks[k]+" faster",s=>s.pairs.every(p=>p.gains[k]>0)]),
      ["Same IDs and stop",s=>s.stable&&s.pairs.every(p=>p.matched)],
      ["Length, EOS and content",s=>s.pairs.every(p=>p.quality)],
      ["All required tests",s=>s.win]
    ];
    el("checks").replaceChildren(...tests.map(([name,test])=>tr([name,results.filter(test).length+" / "+results.length])));
    el("sample").textContent=(db.local?"Local trial with no untimed model precheck. ":"Fresh processes after an initial file check. ")+
      (needed?"Separate mechanism test on a third prompt. ":"Two new public tasks across the main study. ")+
      "The early pause is the largest gap between the first 16 IDs.";
    el("rule").textContent=(needed?"Each mechanism test has one prespecified clock. This one uses "+clocks[needed].toLowerCase()+". ":
      "Require faster first ID, first nonempty text and completion. ")+
      "Require identical IDs and stops in both orders, natural EOS, 128–512 content tokens and a passing content review. Different schedules may propose different numbers of tokens.";
    el("matrix").replaceChildren(...groups.map(({host:h,results})=>{
      const b=node("button",sizeOf(h)+" · "+tasks[h.task]);
      b.setAttribute("aria-pressed",String(selected===key(h)));
      b.onclick=()=>{selected=key(h);render();};
      const s=results[pair];
      b.append(node("small",s.win?"Passed":!s.stable||s.pairs.some(x=>!x.matched)?"Answer changed":
        s.pairs.some(x=>!x.quality)?"Content miss":"Timing miss"));
      return b;
    }));
    detail();
  }
  const tr=(values,cls="")=>{
    const row=node("tr","",cls);
    for(const v of values)row.append(node("td",v));
    return row;
  };
  function detail(){
    const {host:h,rows,results,control_identity:identity}=groups.find(g=>key(g.host)===selected);
    const order=Number(el("order").value),k=el("clock").value;
    const list=rows.filter(r=>r.repeat===order),score=results[pair].pairs[order];
    const a=list.find(r=>r.mode==="relay"),b=list.find(r=>r.mode===(score.best[k]||score.best.wall_ms));
    el("task").textContent="Qwen3 "+sizeOf(h)+" · "+tasks[h.task];
    el("host").textContent=h.processor+" · "+h.threads+" threads"+(db.local?"":
      " · "+h.memory/2**30+" GiB limit · "+(h.peak_bytes/2**30).toFixed(2)+" GiB charged peak · "+
      (Math.max(...rows.map(r=>r.peak_rss_bytes))/2**30).toFixed(2)+" GiB server RSS peak · "+h.precheck_s.toFixed(2)+" s precheck");
    el("job").href="https://github.com/rudycelekli/pagemoe/actions/runs/"+h.run+"/job/"+h.job;
    el("link").href="?"+new URLSearchParams({view,pair,size:el("size").value,case:selected,clock:k,order});
    el("outcome").className=score.best[k]&&a[k]<b[k]?"pass":"";
    el("outcome").textContent=!score.best[k]?"Some streams were too short for this clock.":
      "Relay took "+seconds(a[k])+" s vs "+seconds(b[k])+" s for "+names[b.mode]+". "+
      (score.matched?"":pair==="best"?"At least one control differs. ":"Answers differ. ")+(score.quality?"":"Content requirements missed.");
    el("rows").replaceChildren(...list.map(x=>tr([names[x.mode],seconds(x.verify_ms),seconds(x.offset_ms-x.verify_ms),
      seconds(x.first_id_ms),seconds(x.first_text_ms),x.id16_ms===null?"—":seconds(x.id16_ms),
      seconds(x.wall_ms),x.decode_tps.toFixed(2),seconds(x.p95_gap_ms),seconds(x.max_gap_ms),
      (x.server.draft_n_accepted||0)+" / "+(x.server.draft_n||0)],x===a||x===b?"chosen":"")));
    el("detail").textContent="Seconds in execution order. Other setup includes tokenizer and server startup. RSS includes mapped pages, which can be charged outside the container.";
    const n=Math.min(16,a.ids.length,b.ids.length);
    const gaps=r=>r.token_ms.slice(1,n).map((v,i)=>v-r.token_ms[i]);
    const own=gaps(a),other=gaps(b),peak=Math.max(...own,...other);
    el("reference").textContent=names[b.mode];
    el("seek").hidden=n<2;
    el("scale").textContent="Full height "+seconds(peak)+" s";
    el("steps").replaceChildren(...own.map((v,i)=>{
      const col=node("div","","step");
      for(const [cls,value] of [["own",v],["other",other[i]]]){
        const bar=node("i","",cls);
        bar.style.height=100*value/peak+"%";
        col.append(bar);
      }
      return col;
    }));
    el("axis").replaceChildren(...own.map((_,i)=>node("span",i+2)));
    const seek=el("seek");
    seek.max=n;
    seek.value=2+own.indexOf(Math.max(...own));
    seek.oninput=()=>{
      const i=Number(seek.value)-2;
      el("gap").textContent="Before token "+(i+2)+" · Relay "+seconds(own[i])+" s · "+names[b.mode]+" "+seconds(other[i])+" s";
    };
    if(n>=2)seek.oninput();else el("gap").textContent="No shared interval.";
    const t=a.audit;
    el("traceText").textContent="Target step "+seconds(t.single_us/1000)+" s · Draft slices "+
      (t.widths.join(" → ")||"none")+" positions · "+seconds(t.slice_us/1000)+" s spent on slices. "+
      (t.first_offset===null?"No proposals.":"First proposal after "+(1+t.first_offset)+" streamed tokens. ")+
      (t.retired_offset===null?"No early retirement.":"Stopped proposing after "+(1+t.retired_offset)+" tokens.");
    el("log").replaceChildren(...a.relay.map(([p,kv,dt,s,w,c,action],i)=>tr([i+1,p,kv,seconds(dt/1000),
      s?seconds(s/1000):"—",w,seconds(c/1000),action?"Yes":"No"])));
    el("prompt").textContent=db.prompts[h.task];
    el("agreement").hidden=!identity;
    if(identity){
      el("agreement").textContent=identity.possible?"All four unmodified settings in both orders produced one answer.":
        "The unmodified controls produced "+identity.classes.length+" different transcripts across both orders. They share "+
        identity.common_ids+" initial IDs. One fixed answer could match at most "+identity.largest+" / "+identity.controls+
        " runs. The strict test still includes every control.";
    }
    let common=0;
    while(common<a.ids.length&&common<b.ids.length&&a.ids[common]===b.ids[common])common++;
    el("match").textContent=(a.stop===b.stop&&a.ids.length===b.ids.length&&a.ids.every((x,i)=>x===b.ids[i])?
      "All "+a.ids.length+" IDs and stop reasons match.":"The selected outputs or stops differ after "+common+" matching IDs.")+
      " Review is by output digest. Generated code was never executed.";
    function answer(x){
      const art=node("article"),rev=db.reviews[x.digest];
      art.append(node("h3",names[x.mode]+" · "+(!rev?"Unreviewed":x.correct?"Review passed":"Review failed")),
        node("p",x.content_tokens+" content tokens · "+x.stop+" · "+(h.task==="gaps"?x.quality.examples.length+" examples checked":x.quality.words+" words"),"note"),
        node("pre",x.output,h.task==="gaps"?"":"mail"),node("p",rev?rev.note:"No matching review."));
      return art;
    }
    el("answers").replaceChildren(answer(a),answer(b));
    el("all").replaceChildren(...list.map(answer));
  }
  el("size").onchange=render;
  el("order").onchange=el("clock").onchange=detail;
  el("pair").onchange=()=>{pair=el("pair").value;setup();};
  setup(q.get("clock"));
  el("study").hidden=false;
  el("status").textContent="";
}
fetch("./relay.json").then(r=>r.json()).then(mount).catch(()=>{
  el("status").textContent="Could not load this report. Refresh or use a verified offline copy.";
});
