"use strict";
const el = id => document.getElementById(id);
const node = (tag, text = "") => {
  const n = document.createElement(tag);
  n.textContent = text;
  return n;
};
const pc = x => (100*Math.abs(x)).toFixed(1)+"%";
const delta = x => x === 0 ? "tied" : pc(x)+(x > 0 ? " less" : " more");
const sec = x => (x/1000).toFixed(2)+" s";
const names = {plain:"Plain",stock1:"Draft 1",stock2:"Draft 2",lookup8:"Lookup 8",lookup24:"Lookup 24",pair:"Pair"};
const tasks = {unique:"Clean tags",streak:"Longest run",clinic:"Clinic email",receipt:"Receipt help"};
const find = (s,m,i) => s.rows.find(r=>r.mode===m && r.repeat===i);
const at = (r,i) => r.load_s*1000+r.token_ms[i];

function mount(db) {
  const q = new URLSearchParams(location.search);
  let s = db.studies.find(x=>x.host.size===q.get("size") && x.host.task===q.get("task")) || db.studies[0];
  const canRepeat=x=>db.repeat && x.host.size==="14B" && x.host.task==="unique";
  if(canRepeat(s) && q.get("rep")==="1")s=db.repeat;
  el("sample").onchange=()=>{s=el("sample").value==="1"?db.repeat:db.studies.find(canRepeat);show();};
  let vs = "stock1";
  const hits = k => db.studies.filter(x=>x.result[k]).length;
  el("kind").textContent = db.local ? "Local run · private report" : "Gradia Labs   /   CPU research   /   Qwen3";
  el("raw").hidden = el("link").hidden = el("job").hidden = el("matrix").hidden = db.local;
  el("score").textContent = db.local ? "This report uses your machine’s timings. Unrecognized answers remain ungraded." :
    hits("win")+" of "+db.studies.length+" strict wins against five llama.cpp controls. "+
    hits("practical")+" saved at least 5% twice. "+hits("cheaper")+" were cheaper twice than Draft 1 with matching IDs and draft counts. Linux VMs with CPU and memory limits stand in for laptops.";
  const buttons = db.studies.map(x=>{
    const b = node("button",x.host.size.replace("-Q2","")+" · "+tasks[x.host.task]);
    b.append(node("small",x.result.win ? "Strict win" : "No strict win"));
    b.onclick = () => { s=x; show(); };
    return b;
  });
  el("matrix").replaceChildren(...buttons);

  function show(){
    buttons.forEach((b,i)=>b.setAttribute("aria-pressed",String(s===db.studies[i] || Boolean(s===db.repeat && canRepeat(db.studies[i])))));
    el("replica").hidden=!canRepeat(s);
    if(canRepeat(s)){
      el("sample").value=s===db.repeat?"1":"0";
      el("repstatus").textContent="Fresh runner · "+(db.repeat.result.win?"strict win":"no strict win")+" · excluded from the original eight";
    }
    const h=s.host, t=s.result, orders=t.orders;
    el("badge").className="tag"+(t.win ? " pass":"");
    el("badge").textContent=t.practical?"Strict win · 5% or more":t.win?"Strict win":"No strict win";
    el("title").textContent="Qwen3 "+h.size+" · "+tasks[h.task];
    const issues=[];
    if(orders.some(o=>!o.valid))issues.push("Review or length failed");
    if(orders.some(o=>!o.same))issues.push("Token sequences differ");
    el("verdict").textContent="Pair took "+orders.map(o=>delta(o.saving)+" time than "+names[o.best]).join(", then ")+". "+(issues.length?issues.join(". ")+". Treat times as descriptive.":"All required answers matched and passed.");
    el("matched").textContent=orders.map((o,i)=>(i?"Reverse":"First")+" · "+(o.matched?delta(o.control_saving)+" time":"unmatched work")).join("   /   ");
    el("target").textContent="Draft 1 needed to cut "+orders.map(o=>pc(o.needed)).join(" and ")+" from request time to tie the fastest control.";
    el("prompt").textContent=db.prompts[h.task];
    el("job").href="https://github.com/rudycelekli/pagemoe/actions/runs/"+h.run+"/job/"+h.job;
    el("link").href="?size="+h.size+"&task="+h.task+(s===db.repeat?"&rep=1":"");
    el("host").textContent=[h.processor||h.arch,h.system,h.threads+" threads",
      h.memory?(h.peak_bytes/2**30).toFixed(2)+" GiB peak / "+h.memory/2**30+" GiB limit":"local",
      "Pair formats "+find(s,"pair",0).pair_bits.map(b=>"Q"+b+"_K").join(", ")].join(" · ")+".";
    el("repeat").value="0";
    el("choice").textContent="The local rule selects "+names[s.transfer.route.mode]+" for this workload. Pair must save at least 5% at every observed stop from token 128 and at completion in both orders, with matching answers and setup included.";
    let text="The 5% timing budget is unavailable because the matched answer checks failed.";
    if(s.transfer.first.valid && s.transfer.second.valid){
      const slack=Math.min(s.transfer.first.budget_ms,s.transfer.second.budget_ms);
      text=slack>=0 ? "At the tightest stop, "+slack.toFixed(0)+" ms remains for extra overhead." :
        "Pair would need to save another "+Math.ceil(-slack)+" ms at its tightest stop.";
    }
    if(s.deployment){
      const cost=h.file_cost;
      text+=" Verification used "+(cost.extra_ms+.05*cost.shared_ms).toFixed(0)+" ms of that budget. The final preference is "+names[s.deployment.mode]+".";
    }else text+=" The hosted comparison excludes verification.";
    el("budget").textContent=text;
    el("replay").textContent=Object.entries(s.transfer.results).map(([k,v])=>{
      const rule={acceptance:"At least half the drafts accepted",finish:"At least 5% saved at completion",prefix:"At least 5% saved through all stops"}[k];
      return rule+" → "+names[v.mode]+" ("+sec(Math.abs(v.saved_ms))+(v.saved_ms<0?" lost":" saved")+" vs plain"+(v.valid?"":", failed answer check")+").";
    }).join(" ");
    chart();
  }

  function chart(){
    const k=el("metric").value;
    const value=r=>k==="cold"?1000*r.load_s+r.total_ms:r[k];
    const max=Math.max(...s.rows.map(value));
    const format=v=>k==="load_s"?sec(v*1000):["total_ms","cold","first_ms"].includes(k)?sec(v):
      k==="content_tokens"?String(v):k==="decode_tps"?v.toFixed(2):v.toFixed(0)+" ms";
    const head=node("div");head.className="row head";
    head.append(node("b","Method"),node("i"),node("span","First"),node("span","Reverse"));
    el("chart").replaceChildren(head);
    for(const m of Object.keys(names)){
      const b=node("button"), bars=node("i");
      b.className="row"; b.setAttribute("aria-pressed",String(m===vs));
      b.append(node("b",names[m]),bars);
      for(const i of [0,1]){
        const v=value(find(s,m,i)), mark=node("em");
        mark.style.width=(v/max*100)+"%";bars.append(mark);
        b.append(node("span",format(v)));
      }
      b.onclick=()=>{vs=m==="pair"?"stock1":m;chart();el("chart").children[1+Object.keys(names).indexOf(vs)].focus();};
      el("chart").append(b);
    }
    inspect();
  }

  function inspect(){
    const i=Number(el("repeat").value), p=find(s,"pair",i), r=find(s,vs,i);
    const n=Math.min(r.content_tokens,p.content_tokens);
    const diffs=Array.from({length:n},(_,j)=>at(r,j)-at(p,j));
    const extent=Math.max(1,...diffs.map(Math.abs));
    const same=r.ids.length===p.ids.length && p.ids.every((v,j)=>r.ids[j]===v);
    el("lead").textContent="Pair vs "+names[vs]+", including setup. Green above the line means Pair arrived earlier. Orange means later. "+(same?"Token IDs match.":"IDs differ. These positions may represent different text.");
    const bars=diffs.map(v=>{
      const bar=node("i"), fill=node("b"), h=50*Math.abs(v)/extent;
      fill.style.background=v>=0?"var(--green)":"#cf5821";
      fill.style.height=h+"%";fill.style.top=(v<0?50:50-h)+"%";
      bar.append(fill);return bar;
    });
    el("bars").replaceChildren(...bars);
    const seek=el("seek");seek.max=n;seek.value=Math.min(128,n);
    let last=0;
    seek.oninput=()=>{
      const j=Number(seek.value)-1;
      bars[last].className="";bars[j].className="here";last=j;
      el("position").textContent="Token "+(j+1)+" of "+n+" · Pair "+sec(at(p,j))+" · "+names[vs]+" "+sec(at(r,j))+" · "+delta(diffs[j]/at(r,j))+" time";
    };
    seek.oninput();
    el("answers").replaceChildren(...[p,r].map(row=>{
      const a=node("article"),review=db.reviews[row.digest],t=row.server;
      const text=node("pre",row.output);
      if(row.words)text.className="mail";
      const stat=node("p",row.content_tokens+" tokens · "+row.stop+" · "+(t.draft_n?(t.draft_n_accepted||0)+"/"+t.draft_n+" accepted":"no drafts")+
        (row.words?" · "+row.words+" words":" · "+row.assertions.filter(Boolean).length+"/"+row.assertions.length+" literal checks"));
      stat.className="note";
      a.append(node("h3",names[row.mode]+" · "+(!review?"Unreviewed":row.correct?"Passed":"Failed")),stat,text,node("p",review?review.note:"This answer needs review."));
      return a;
    }));
  }
  el("metric").onchange=chart;
  el("repeat").onchange=inspect;
  show();
  el("status").textContent="";el("study").hidden=false;
}
fetch("./pair.json").then(r=>r.json()).then(mount).catch(()=>{
  el("status").textContent="Could not load the paired study. Refresh or use the offline report.";
});
