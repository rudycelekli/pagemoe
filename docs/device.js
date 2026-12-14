"use strict";
const $=id=>document.getElementById(id);
const labels={"14B":"14B · Q4_K_M","32B-Q2":"32B · Q2_K","4B":"4B · Mac",
  code:"Python",writing:"Email",revision:"Edit notice",refactor:"Refactor",
  plain:"Plain",stock1:"Draft 1",stock2:"Draft 2",lookup8:"Lookup 8",lookup24:"Lookup 24",
  wide:"Wide",lookup48:"Lookup 48",letter:"Letter",rename:"Rename",device:"Device",fixed:"Fixed prices",paced:"Paced"};
const tasks=["revision","refactor","code","writing"],follow=["letter","rename"],sizes=["14B","32B-Q2","4B"];
function el(tag,text){
  const n=document.createElement(tag);
  if(text!==undefined)n.textContent=text;
  return n;
}
const secs=ms=>(ms/1000).toFixed(2)+" s";
function mount(data){
  const params=new URLSearchParams(location.search);
  let size=sizes.includes(params.get("size"))?params.get("size"):"14B";
  let task=[...tasks,...follow].includes(params.get("task"))?params.get("task"):"revision";
  const local=data.local===true;
  let confirm=!local&&params.get("rep")==="1";
  if(local){
    const h=data.studies[0].host;
    size=h.size;task=h.task;
    $("model").textContent="Local GGUF · "+size+" · "+labels[task];
    $("task").hidden=true;
    for(const id of ["link","matrix","jump","raw"])$(id).hidden=true;
  }
  let selected="device",candidate,s;
  const study=(size,task)=>data.studies.find(x=>x.host.size===size&&x.host.task===task);
  const verdict=x=>x.result.win?"Win":x.result.reps.some(r=>!r.quality)?"Quality":
    !x.result.stable||x.result.reps.some(r=>!r.exact)?"IDs":"Time";
  const row=(mode,i=Number($("repeat").value))=>s.rows.find(r=>r.mode===mode&&r.repeat===i);
  const pair=mode=>[row(mode,0),row(mode,1)];
  const select=(id,items,current,change)=>{
    $(id).replaceChildren(...items.map((key,i)=>{
      const b=el("button",labels[key]);
      if(follow.includes(key))b.className="follow";
      b.setAttribute("aria-pressed",String(key===current));
      b.onclick=()=>{confirm=false;change(key);reset();$(id).children[i].focus()};
      return b;
    }));
  };
  function reset(){
    if(!local&&!study(size,task))task="revision";
    const other=data.repeats?.find(x=>x.host.size===size&&x.host.task===task);
    confirm=confirm&&!!other;
    s=confirm?other:study(size,task);
    $("sample").parentElement.hidden=!other;
    $("sample").value=confirm?"1":"0";
    $("sample").onchange=()=>{confirm=$("sample").value==="1";reset()};
    const missing=s.rows.find(r=>r.audit?.gap);
    $("replica").hidden=!other&&!missing;
    $("coverage").textContent=missing?"One missing "+labels[missing.mode]+" step timer in the "+(missing.repeat?"reverse":"forward")+" order. Width inferred from server totals. Full reply times recorded.":"All controller steps recorded. Same prompt on a separate VM.";
    const wide=follow.includes(task);
    selected=candidate=wide?"wide":"device";
    $("scope").textContent=local?(s.decision?"Local choice · "+labels[s.decision.mode]+" · "+(s.decision.margin?(s.decision.margin*100).toFixed(1)+"% minimum saving vs plain including setup on this prompt.":"No verified 5% saving in both orders."):"Local comparison."):
      wide?"Follow-up · Wide checks up to 32 guesses. On two new edits we added lookup 48 and kept the original controller for comparison.":
      size==="4B"?"Separate native experiment · Device vs native plain and Paced.":"First study · Device checks up to 8 guesses. Compare it with five clean llama.cpp controls. Dashed tabs open a separate follow-up.";
    $("repeat").value="0";
    if(!local)select("model",sizes,size,k=>size=k);
    if(!local)select("task",[...tasks,...follow].filter(t=>study(size,t)),task,k=>task=k);
    const native=!local&&size==="4B",h=s.host;
    const q=verdict(s);
    $("badge").className=s.result.win?"tag pass":"tag";
    $("badge").textContent={Win:"Faster with matching answers",Quality:"Quality or length check failed",IDs:"Different token IDs",Time:"No repeatable speed win"}[q];
    $("headline").textContent=labels[candidate]+" took "+pair(candidate).map(r=>secs(r.total_ms)).join(" and ")+".";
    const refs=s.result.reps.map((r,i)=>labels[r.best]+" at "+secs(row(r.best,i).total_ms));
    $("verdict").textContent=(local?"Fastest local controls":native?"Fastest native controls":"Fastest unmodified llama.cpp controls")+" — "+refs.join(" and ")+". "+
      (q==="Quality"?"Inspect the answers before comparing speed.":q==="IDs"?"Timing alone cannot establish a win.":"The checked answers matched token for token.");
    if(s.result.win&&Math.min(...s.result.reps.map((v,i)=>v.saved_ms/row(v.best,i).total_ms))<0.01)
      $("verdict").textContent+=" A margin below 1% in one order could reflect noise.";
    const costs=s.calibration.prices_us;
    $("prices").replaceChildren(...costs.map(c=>{
      const b=el("div");b.style.height=c*100/Math.max(...costs)+"%";return b;
    }));
    $("price-labels").replaceChildren(...costs.map((c,i)=>{
      const t=el("span",[0,1,2,4,8,16,32][i]+(wide?"":" ahead"));t.append(el("b",(c/1e6).toFixed(2)+"s"));return t;
    }));
    $("machine").textContent=local?h.system+" · "+h.arch+" · "+h.threads+" threads · "+(h.target_only?"no neural controls":"both neural controls"):native?"Native 4B · M4 Pro · 24 GiB Mac · 8 MiB weight window · no enforced limits":
      h.processor.replace(/ \d+-Core Processor$/,"")+" · Linux VM · 4 CPU quota · "+h.memory/2**30+" GiB limit · no swap";
    $("link").href="https://rudycelekli.github.io/pagemoe/device.html?size="+size+"&task="+task+(confirm?"&rep=1":"");
    $("job").hidden=native||local;
    if(!native&&!local)$("job").href="https://github.com/rudycelekli/pagemoe/actions/runs/"+h.run+"/job/"+h.job;
    $("prompt").textContent=data.prompts[task];
    $("amortize").textContent="Calibration took "+s.calibration.total_s.toFixed(2)+" s. "+
      (s.result.amortize?"At the smaller measured request saving, "+s.result.amortize+" similar replies would recover it. This estimate assumes the same savings and excludes setup.":"No verified payback against the fastest control in both orders.");
    const eligible=s.result.stable&&s.rows.filter(r=>["plain","stock1","stock2","lookup8","lookup24","lookup48",candidate,...(native?["paced"]:[])].includes(r.mode))
      .every(r=>r.correct&&r.eligible&&r.ids.length===row(candidate,0).ids.length&&r.ids.every((t,i)=>t===row(candidate,0).ids[i]));
    $("repeat-cost").hidden=!eligible;
    $("count").oninput=()=>{
      const n=Number($("count").value);
      const changes=s.result.reps.map(r=>n*r.including_setup_ms-1000*s.calibration.total_s);
      $("scenario").textContent=n+(n===1?" reply":" replies")+" · "+changes.map((v,i)=>
        (i?"reverse":"forward")+" order "+secs(Math.abs(v))+(v>0?" saved":" extra")).join(" · ");
    };
    $("count").oninput();
    chart();inspect();if(!local)matrix();
  }
  function chart(){
    const key=$("metric").value;
    const score=r=>key==="setup"||key==="cold"?r.total_ms+1000*r.load_s+
      (key==="cold"&&["device","wide"].includes(r.mode)?s.calibration.total_s*1000:0):r[key];
    const max=Math.max(...s.rows.map(score));
    const cost=m=>pair(m).reduce((sum,r)=>sum+score(r),0);
    const speed=key==="decode_tps";
    const modes=[...new Set(s.rows.map(r=>r.mode))].sort((a,b)=>(speed?-1:1)*(cost(a)-cost(b)));
    const head=el("div");head.className="row head";
    head.append(el("b","Method"),el("i"),el("span","Forward"),el("span","Reverse"));
    $("chart").replaceChildren(head,...modes.map((m,i)=>{
      const b=el("button"),bars=el("i"),values=pair(m).map(score);
      b.className="row";b.setAttribute("aria-pressed",String(m===selected));
      for(const v of values){
        const bar=el("em");bar.style.width=100*v/max+"%";bars.append(bar);
      }
      b.append(el("b",labels[m]),bars,...values.map(v=>el("span",speed?v.toFixed(2)+" t/s":secs(v))));
      b.onclick=()=>{selected=m;chart();answers();$("chart").children[i+1].focus()};
      return b;
    }));
    $("reading").textContent=(speed?"Higher":"Lower")+" is better. Select a method to read its answer. "+
      (key==="cold"?"One full calibration charged separately to each calibrated method. This is an estimate. Fixed prices use the measured single-step scale without charging for the probe.":"The verdict uses full request time, including prompt processing and excluding model setup and calibration.");
  }
  function answers(){
    const rows=[row(selected),row(selected==="plain"?candidate:"plain")];
    const [a,b]=rows.map(r=>r.ids);let i=0;
    while(i<a.length&&i<b.length&&a[i]===b[i])i++;
    $("parity").textContent=i===a.length&&i===b.length?"Identical IDs for this pair.":"First difference at token "+(i+1)+".";
    $("answers").replaceChildren(...rows.map(r=>{
      const article=el("article"),pre=el("pre",r.output);
      pre.tabIndex=0;if(["revision","writing","letter"].includes(task))pre.className="mail";
      let edit="Exact requested edit.";
      if(!r.correct&&data.expected?.[task]){
        const expected=data.expected[task].split("\n"),got=r.output.trim().split("\n");
        let k=0;
        while(k<expected.length&&expected[k]===got[k])k++;
        edit="First difference on line "+(k+1)+". Expected “"+(expected[k]??"end of text")+"”.";
      }
      const note=el("p",(data.reviews[r.digest]&&data.reviews[r.digest].pass===undefined?"Unreviewed. ":r.correct?"Passed. ":"Failed. ")+(data.reviews[r.digest]?.note||
        edit));
      note.className=r.correct?"note":"note warn";
      article.append(el("h3",labels[r.mode]),el("small",r.content_tokens+" tokens"+(r.words?" · "+r.words+" words":"")+
        (r.eligible?"":" · outside length or stop requirement")),pre,note);
      return article;
    }));
  }
  function inspect(){
    const r=row(candidate),events=[...(r[candidate]||r.lookup.device)],a=r.audit,sim=r.simulation;
    if(a.gap)events.splice(a.gap.index,0,a.gap.derived);
    $("calls").textContent=events.length+" decisions · "+a.accepted+" of "+a.offered+" guesses accepted · "+a.hidden_origins+" extra prefixes studied inside blocks. Taller bars mean more guesses. Gray marks are plain steps.";
    $("steps").replaceChildren(...events.map(e=>{
      const bar=el("i");bar.className=e[5]?"":"zero";bar.style.height=(e[5]?16*(1+Math.log2(e[5])):4)+"%";return bar;
    }));
    const seek=$("seek");seek.max=String(events.length-1);seek.value=String(Math.max(0,events.findIndex(e=>e[5])));
    let prev=-1;
    seek.oninput=()=>{
      const i=Number(seek.value),[n,elapsed,group,count,credit,k]=events[i];
      if(prev>=0)$("steps").children[prev].classList.remove("here");
      $("steps").children[i].classList.add("here");prev=i;
      $("step").textContent="Step "+(i+1)+" · "+n+" IDs committed · "+count+" candidates · "+k+" proposed · "+(credit/1e6).toFixed(2)+" s of estimated credit";
      $("why").textContent=(count?(group<2?"Source text":"Earlier output")+" supplied a continuation. "+
        (k?"The controller selected a prefix to verify.":"No available width cleared both cost checks."):"No usable continuation. The target predicts one token.")+
        (elapsed===null?" Width inferred. The previous interval was not recorded.":elapsed?" The previous step took "+(elapsed/1000).toFixed(1)+" ms.":"");
    };
    seek.oninput();
    $("sim").textContent=[["Plain",sim.plain_us],["Issued labels only",sim.chosen_only_us],["All prefixes",sim.shadow_us],["Retry reserve",sim.retry_us],["Safe oracle",sim.safe_us],["Free oracle",sim.oracle_us],["Minimum reserve",sim.reserve_us]]
      .map(([label,us])=>label.padEnd(20)+secs(us/1000)).join("\n");
    $("simulation").textContent="The safe oracle has the same four-step reserve as the controller. The free oracle drops that limit. Minimum reserve is the smallest budget that would let a perfect scheduler attain the free optimum. The replay policies hold prices fixed. Retry reserve protects the cost of a later strong match after a weak guess fails. Learning from all prefixes uses labels from skipped opportunities. The real run also updated its timing estimates.";
    if(r.restart){
      const f=r.restart;
      $("simulation").textContent+=" With the recorded clock, the retry rule first changes the decision at "+f.at+" tokens, from "+f.old+" to "+f.new+" guesses. Scoring both continuations with median costs gives "+secs(f.standard_us/1000)+" for the original and "+secs(f.retry_us/1000)+" with the reserve. These are simulations.";
    }
    if(r.transfer_us){
      $("sim").textContent+="\n\nProfile from VM running";
      for(const t of (candidate==="wide"?follow:tasks))$("sim").textContent+="\n"+(labels[t]+(t===task?" · here":"")).padEnd(20)+secs(r.transfer_us[t]/1000);
      $("simulation").textContent+=" The profile rows switch the profile used to plan guesses. Each schedule is scored at this machine’s median prices for the same answer. These estimates do not measure another execution.";
    }
    answers();
  }
  function matrix(){
    function grid(id,models,columns){
    const out=[el("span"),...columns.map(t=>el("b",labels[t]))];
    for(const model of models){
      const k=el("b",model);k.className="label";out.push(k);
      for(const t of columns){
        const x=study(model,t),b=el("button",verdict(x));
        b.className=x.result.win?"won":"lost";
        b.setAttribute("aria-current",String(x.host.task===task&&x.host.size===size));
        b.setAttribute("aria-label",model+" "+labels[t]+" "+verdict(x));
        b.onclick=()=>{size=model;task=t;confirm=false;reset();$("model").children[sizes.indexOf(model)].focus();$("model").scrollIntoView()};
        out.push(b);
      }
    }
    $(id).replaceChildren(...out);
    }
    grid("overview",sizes,tasks);
    grid("followup",sizes.slice(0,2),follow);
    const more=data.studies.filter(x=>follow.includes(x.host.task));
    $("extra").textContent=more.filter(x=>x.result.win).length+" of 4 follow-up comparisons passed all checks. New edits and a sixth unmodified control. Compare methods within each job.";
    const vm=data.studies.filter(x=>x.host.size!=="4B"&&tasks.includes(x.host.task));
    $("overall").textContent=vm.filter(x=>x.result.win).length+" of 8 large-model comparisons passed all checks. Quality includes length and stop conditions. IDs marks token differences. Time means the controller did not finish first twice.";
  }
  $("metric").onchange=chart;$("repeat").onchange=inspect;
  reset();$("app").hidden=false;$("status").textContent="";
}
fetch("./device.json").then(r=>{if(!r.ok)throw Error("missing data");return r.json()}).then(mount)
 .catch(()=>{$("status").textContent="Could not open the study. Reload or use the recorded results link below."});
