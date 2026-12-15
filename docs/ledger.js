"use strict";
const el = id => document.getElementById(id);
const node = (tag, text = "") => {
  const e=document.createElement(tag);
  e.textContent=text;
  return e;
};
const names={ledger:"Ledger",plain:"Plain",stock1:"Draft 1",stock2:"Draft 2",lookup8:"Lookup 8",lookup24:"Lookup 24",
  off:"Off",pair:"Pair",always:"Always",censored:"Censored"};
const tasks={batches:"Shipping",balances:"Accounts",move:"Studio email",backup:"Notes guide"};
const pct=v=>(Math.abs(v)*100).toFixed(1)+"%";
const diff=v=>pct(v)+(v>0?" less":" more");
const sec=v=>(v/1000).toFixed(2)+" s";
const span=v=>v[0]===v[1]?String(v[0]):v.join("–");
const get=(s,m,i)=>s.rows.find(r=>r.mode===m&&r.repeat===i);
function mount(db) {
  const q=new URLSearchParams(location.search);
  const studies=db.studies;
  let s=studies.find(d=>d.host.size===q.get("size")&&d.host.task===q.get("task"))||studies[0];
  let vs="plain";
  el("kind").textContent=db.local?"Private CPU report":"Gradia Labs   /   Two logical CPUs   /   Linux VMs";
  el("matrix").hidden=el("link").hidden=el("raw").hidden=el("job").hidden=db.local;
  const buttons=studies.map(g=>{
    const b=node("button",g.host.size.split("-")[0]+" · "+tasks[g.host.task]);
    const t=g.results.ledger;
    if(t.win)b.className="yes";
    b.append(node("small",t.win?"Strict win":t.orders.every(x=>x.saving>0)?"Faster · check failed":"No strict win"));
    b.onclick=()=>{s=g;show();};
    return b;
  });
  el("matrix").replaceChildren(...buttons);
  function show(){
    buttons.forEach((b,i)=>b.setAttribute("aria-pressed",String(studies[i]===s)));
    const h=s.host, t=s.results.ledger, k=s.results.pair;
    el("title").textContent="Qwen3 "+h.size+" · "+tasks[h.task];
    el("badge").className="tag"+(t.win?" pass":"");
    el("badge").textContent=t.practical?"Strict win · at least 5%":t.win?"Strict win":"No strict win";
    const reasons=[];
    if(t.orders.some(x=>!x.quality))reasons.push("quality or length");
    if(t.orders.some(x=>!x.same))reasons.push("different token IDs");
    if(t.orders.some(x=>x.saving<=0))reasons.push("wall time");
    el("result").textContent="Ledger took "+t.orders.map(x=>diff(x.saving)+" time than "+names[x.best]).join(", then ")+". "+
      (reasons.length?"Missed criteria include "+reasons.join(", ")+".":"The required replies matched and passed.");
    el("stats").textContent=db.local?"THIS RUN":studies.filter(g=>g.results.ledger.win).length+" / "+studies.length+" STRICT WINS";
    el("summary").textContent=t.feedback?"Ledger also beat both feedback controls by 5% or more with matching, eligible answers.":"No qualifying 5% win over both feedback controls on this task.";
    el("kernel").textContent="Same binary, kernel on vs off · "+k.orders.map(x=>x.kernel_matched?diff(x.gain.off)+" time":"unmatched work").join(" / ")+".";
    el("job").href="https://github.com/rudycelekli/pagemoe/actions/runs/"+h.run+"/job/"+h.job;
    el("link").href="?size="+h.size+"&task="+h.task;
    el("host").textContent=[h.processor,h.system,h.threads+" threads",db.local?"local":(h.peak_bytes/2**30).toFixed(2)+" GiB peak / "+h.memory/2**30+" GiB limit"].join(" · ")+".";
    el("prompt").textContent=db.prompts[h.task];
    el("repeat").value="0";
    vs=t.orders[0].best;
    chart();replay();
  }
  function replay(){
    const r=get(s,"ledger",Number(el("repeat").value)), a=r.audit;
    const events=r.decisions.slice(0,-1);
    const marks=events.map(e=>{
      const i=node("i"),hit=e[4]===r.ids[e[0]-r.input_ids.length+1];
      i.className=e[8]?(hit?"offer hit":"offer"):(hit?"missed":"");
      return i;
    });
    el("track").replaceChildren(...marks);
    el("trace").textContent=a.accepted+" of "+a.offered+" offers accepted. "+a.virtual_hits+" of "+a.declined+" skips matched. Hiding skipped outcomes would change "+a.changed+" decisions on these same observations.";
    const slider=el("seek");
    slider.max=events.length;
    const example=marks.findIndex(i=>i.className==="missed");
    slider.value=example<0?1:example+1;
    let prev=0;
    slider.oninput=()=>{
      const j=Number(slider.value)-1,e=events[j];
      marks[prev].classList.remove("selected");
      marks[j].classList.add("selected");prev=j;
      const outcome=e[4]===r.ids[e[0]-r.input_ids.length+1]?"matched":"missed";
      const reason=j<4||j%32<2?"scheduled probe":"learned decision";
      el("event").textContent="Step "+(j+1)+" / "+events.length+" · "+reason+" · "+(e[8]?"offered":"skipped")+" · "+outcome+
        " · draft confidence "+pct(e[5]/1e6)+" · estimated match "+pct(e[6]/1e6)+" · cutoff "+(e[7]>1e6?"above 100%":pct(e[7]/1e6))+" · draft "+(e[3]/1000).toFixed(1)+" ms";
    };
    slider.oninput();
    el("info").textContent="The best possible schedule could fit "+span(a.offered_only)+" pairs using only offered outcomes to bound it. With skipped outcomes revealed the range is "+span(a.all_labels)+". Tokens inside accepted pairs can still hide opportunities.";
    const price=el("price");
    price.oninput=()=>{
      const c=Number(price.value)/100;
      const gap=a.all_labels.map(opt=>Math.max(0,1-c)*opt-a.accepted+c*a.offered);
      el("cost").textContent="At "+pct(c)+" cost, the simulated gap is "+span(gap.map(x=>x.toFixed(1)))+" units.";
    };
    price.oninput();
    el("sensors").hidden=!r.before;
    if(r.before){
      const reading=o=>[(o.available_bytes/2**30).toFixed(1)+" GiB available",
        o.plugged==null?"power unknown":o.plugged?"plugged in":"battery",
        o.cpu_celsius==null?"temperature unknown":o.cpu_celsius+" °C"].join(", ");
      el("sensor").textContent="Ledger before · "+reading(r.before)+". After · "+reading(r.after)+".";
    }
    answers();
  }
  function chart(){
    const k=el("metric").value, max=Math.max(...s.rows.map(r=>r[k]));
    const format=v=>k==="content_tokens"?String(v):k==="decode_tps"?v.toFixed(2):k==="load_s"?sec(1000*v):
      k.endsWith("gap_ms")?v.toFixed(0)+" ms":sec(v);
    const hdr=node("div");hdr.className="row hdr";
    hdr.append(node("b","Method"),node("i"),node("span","First"),node("span","Reverse"));
    el("chart").replaceChildren(hdr);
    for(const m of Object.keys(names)){
      const b=node(m==="ledger"?"div":"button"), bars=node("i");
      b.className=m==="ledger"?"row main":"row";
      b.append(node("b",names[m]),bars);
      for(const i of [0,1]){
        const v=get(s,m,i)[k],mark=node("em");
        mark.style.width=100*v/max+"%";bars.append(mark);b.append(node("span",format(v)));
      }
      if(m!=="ledger"){
        b.setAttribute("aria-pressed",String(m===vs));
        b.onclick=()=>{
          vs=m;
          for(const other of Array.from(el("chart").children).slice(2))other.setAttribute("aria-pressed",String(other===b));
          answers();
        };
      }
      el("chart").append(b);
    }
  }
  function answers(){
    const rows=["ledger",vs].map(m=>get(s,m,Number(el("repeat").value)));
    el("parity").textContent=JSON.stringify(rows[0].ids)===JSON.stringify(rows[1].ids)?"Token IDs match.":"Token IDs differ. Interpret timing differences with care.";
    el("answers").replaceChildren(...rows.map(r=>{
      const a=node("article"),review=db.reviews[r.digest],text=node("pre",r.output),q=r.quality;
      const stat=node("p",r.content_tokens+" tokens · "+r.stop+" · "+(q.words?q.words+" words":q.assertions.filter(Boolean).length+"/"+q.assertions.length+" literal checks"));
      if(q.words)text.className="mail";
      stat.className="note";
      a.append(node("h3",names[r.mode]+" · "+(!review?"Unreviewed":r.correct?"Passed":"Failed")),stat,text,node("p",review?review.note:"This output needs review."));
      return a;
    }));
  }
  el("metric").onchange=chart;el("repeat").onchange=replay;
  show();el("status").textContent="";el("study").hidden=false;
}
fetch("./ledger.json").then(r=>r.json()).then(mount).catch(()=>{
  el("status").textContent="Could not load the study. Refresh or use the offline report.";
});
