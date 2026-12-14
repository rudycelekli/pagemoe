"use strict";
const el=id=>document.getElementById(id);
const names={three:"1 CPU · 3 GiB",one:"1 CPU · 4 GiB",bursts:"4 GiB repeat",fair:"Book fair",lookup24:"Lookup 24",lookup48:"Lookup 48",paced4:"Paced 4",two:"2 CPUs · 6 GiB",mac:"Mac · 24 GiB",train:"Train notice",
  river:"River notice",visit:"Visitor guide",guide:"Memory guide",code:"Python",
  metered:"Metered",paced:"Paced",plain:"Plain greedy",lookup8:"Lookup 8",stock2:"Draft 2",
  ngram:"Lookup + draft",guarded:"Previous guard"};
function node(tag,text) {
  const n=document.createElement(tag);
  if (text!==undefined) n.textContent=text;
  return n;
}
function strip(id,entries){
  el(id).replaceChildren(...entries.map(([key,value])=>{
    const box=node("div");
    box.append(node("small",key),node("b",value));
    return box;
  }));
}
const seconds=ms=>ms==null?"—":ms<1000?ms.toFixed(1)+" ms":(ms/1000).toFixed(2)+" s";
const lookup=(r,key)=>key==="setup"?r.load_s*1000+r.total_ms:r[key];
const format=(value,key)=>key==="decode_tps"?value.toFixed(2)+" t/s":seconds(value);
function showRecord(r,plain,data){
  el("mode").textContent=names[r.mode]+" · "+r.content_tokens+" IDs";
  strip("summary",[["Full request",seconds(r.total_ms)],["First ID",seconds(r.first_ms)],
    ["Longest pause",seconds(r.max_gap_ms)],["Decode rate",format(r.decode_tps,"decode_tps")]]);
  const path=document.createElementNS("http://www.w3.org/2000/svg","path");
  path.setAttribute("d",r.token_ms.map(ms=>"M"+(999*ms/r.total_ms).toFixed(2)+" 6v68").join(""));
  path.setAttribute("stroke","#006b51");
  path.setAttribute("stroke-width","1.6");
  el("timeline").replaceChildren(path);
  const same=plain.ids.join()===r.ids.join();
  el("answer-note").textContent="Each line marks an ID arrival. "+r.stop.toUpperCase()+" · "+
    (same?"Same IDs as plain":"IDs differ from plain")+" · "+(r.correct?"Answer check passed":"Answer check failed")+
    " · "+seconds(r.load_s*1000)+" setup excluded.";
  el("input").textContent=data.prompts[r.task];
  el("output").textContent=r.output;
  el("review").textContent=(r.words?r.words+" words. ":"")+(data.reviews[r.digest]?.note||"Compared with the expected revision after trimming outer whitespace.")+
    (r.examples?" Verified "+r.examples.verified+" of "+r.examples.total+" example answers arithmetically.":"");
  const w=r.work;
  el("work").textContent=w?w.calls+" verifier calls · "+w.positions+" positions · "+w.calls_saved+
    " calls saved · "+w.extra_positions+" extra positions compared with plain on this transcript. Worst excess was "+
    w.peak_excess+" of 8 permitted work units.":"This response has no metered work certificate.";
  if(r.lookup&&!w) el("work").textContent=r.lookup.passes+" verifier calls · "+r.lookup.positions+" positions · no metered bound.";
  if(r.mode==="plain") el("work").textContent=r.content_tokens+" calls · "+r.content_tokens+" positions after the first ID, including the final stop on a complete reply.";
  if(r.binary!=="native"&&r.peak_rss_bytes) el("work").textContent+=" Peak server RSS was "+(r.peak_rss_bytes/2**30).toFixed(2)+" GiB.";
  el("raw").textContent=r.ids.map((id,i)=>id+" @ "+r.token_ms[i].toFixed(1)+" ms").join("   ");
}
let frame;
function playback(left,right){
  const play=el("play"),seek=el("seek");
  const duration=Math.max(left.total_ms,right.total_ms);
  const rows=[left,right];
  const cards=rows.map(r=>{
    const box=node("div"),info=node("small"),text=node("pre");
    box.append(node("b",names[r.mode]),info,text);
    return {box,info,text};
  });
  el("streams").replaceChildren(...cards.map(c=>c.box));
  let diff=0;
  while(diff<left.ids.length&&left.ids[diff]===right.ids[diff]) diff++;
  const exact=diff===left.ids.length&&diff===right.ids.length;
  el("difference").textContent=(exact?"Identical token IDs.":"First difference at token "+(diff+1)+".")+
    " Recorded ID arrivals, decoded to stable text. Each run starts at the request, after setup.";
  function pause(){
    if(frame!==undefined) cancelAnimationFrame(frame);
    frame=undefined;
    play.textContent="Replay at 5×";
  }
  function draw(ms){
    seek.value=String(Math.round(ms/duration*1000));
    el("clock").textContent=seconds(ms)+" / "+seconds(duration);
    rows.forEach((r,i)=>{
      const {info,text}=cards[i];
      let n=r.token_ms.findIndex(t=>t>ms);
      if(n<0)n=r.ids.length;
      info.textContent=Math.min(n,r.content_tokens)+" / "+r.content_tokens+" tokens"+
        (ms>=r.total_ms?" · finished":n===0?" · waiting":"");
      text.textContent=n?r.output.slice(0,r.text_ends[n-1]):"";
      text.scrollTop=text.scrollHeight;
    });
  }
  pause();
  draw(Math.min(left.total_ms,right.total_ms));
  seek.oninput=()=>{pause();draw(Number(seek.value)/1000*duration)};
  play.onclick=()=>{
    if(frame!==undefined){pause();return}
    const start=performance.now();
    play.textContent="Pause";
    function tick(){
      const ms=Math.min((performance.now()-start)*5,duration);
      draw(ms);
      if(ms<duration) frame=requestAnimationFrame(tick);
      else pause();
    }
    tick();
  };
}
function init(data){
  let study,mode;
  function setStudy(s){
    study=s;
    el("hardware").replaceChildren(...data.studies.map(option=>{
      const b=node("button",names[option.name]);
      b.setAttribute("aria-pressed",String(s===option));
      b.onclick=()=>{setStudy(option);el("hardware").children[data.studies.indexOf(option)].focus()};
      return b;
    }));
    el("machine").textContent=study.name==="mac"?"M4 Pro · native 4B · adaptive readers · 8 MiB weight buffer · no resource ceiling":
      "Linux VM · "+s.host.processor.replace(/ \d+-Core Processor$/,"")+" · swap disabled · GGUF · unmodified llama.cpp controls"+
      (s.name!=="two"?" · 1 CPU · offline inference":"")+
      ((s.name==="bursts"||s.name==="three")?" · fresh model copy in container":"");
    const tasks=Object.keys(study.results);
    el("task").replaceChildren(...tasks.map(t=>{
      const o=node("option",names[t]);o.value=t;return o;
    }));
    el("task").value=tasks[0];
    setTask();
  }
  function setTask(){
    mode=study.candidate;
    el("repeat").value="0";
    render();
  }
  function render(){
    const task=el("task").value,metric=el("metric").value;
    const results=study.results[task],rows=study.rows.filter(r=>r.task===task);
    const by=m=>rows.filter(r=>r.mode===m).sort((a,b)=>a.repeat-b.repeat);
    const candidate=by(study.candidate), reference=results.reps.map((x,i)=>by(x.best)[i]);
    const quality=results.reps.every(x=>x.quality), exact=results.reps.every(x=>x.exact);
    const reasons=[!quality&&"Answer or length check failed",!exact&&"Token IDs differed",
      results.reps[0].digest!==results.reps[1].digest&&"Outputs changed between runs"].filter(Boolean);
    el("status").className=results.win?"good":"";
    el("status").textContent=results.win?"Passed in both orders":reasons.length?"No strict comparison":"No repeatable speed win";
    const label=names[study.candidate],base=results.reps.map(x=>names[x.best]);
    if(reasons.length){
      el("judgment").textContent="Check the answers before comparing speed.";
      el("why").textContent=reasons.join(" · ")+". The times below describe individual responses.";
    }else {
      el("judgment").textContent=label+" took "+candidate.map(r=>seconds(r.total_ms)).join(" and ")+".";
      const ratios=candidate.map((r,i)=>100*(r.total_ms/reference[i].total_ms-1));
      const change=ratios.map(x=>Math.abs(x).toFixed(1)+"%").join(" and ");
      const effect=ratios.every(x=>x<0)?change+" less time than ":ratios.every(x=>x>0)?change+" more time than ":"Mixed results against ";
      const control=base[0]===base[1]?base[0]+" ("+reference.map(r=>seconds(r.total_ms)).join(" and ")+")":
        reference.map((r,i)=>base[i]+" at "+seconds(r.total_ms)).join(" and ");
      el("why").textContent=effect+"the fastest "+(study.name==="mac"?"native baseline":"tested upstream control")+
        " in each order — "+control+". Timings include the prompt.";
    }
    el("secondary").textContent="";
    if(results.short){
      const shorter=by("paced4"), missed=shorter.every(r=>r.max_gap_ms>=500);
      el("secondary").textContent="Paced 4 had maximum gaps of "+shorter.map(r=>seconds(r.max_gap_ms)).join(" and ")+
        (missed?". Both missed the 500 ms target.":results.short.win?". Both passed the speed and pause targets.":". The combined test failed.");
    }
    const modes=[...new Set(rows.map(r=>r.mode))];
    const max=Math.max(...rows.map(r=>lookup(r,metric)),1e-6);
    const mean=m=>by(m).reduce((a,b)=>a+lookup(b,metric),0)/2;
    const order=metric==="decode_tps"?-1:1;
    modes.sort((a,b)=>order*(mean(a)-mean(b)));
    el("bars").replaceChildren(...modes.map((m,j)=>{
      const b=node("button"),track=node("i"),vals=by(m).map(r=>lookup(r,metric));
      b.setAttribute("aria-pressed",String(m===mode));
      for(const val of vals){const bar=node("em");bar.style.width=(100*val/max)+"%";track.append(bar)}
      b.append(node("b",names[m]),track,...vals.map(v=>node("span",format(v,metric))));
      b.onclick=()=>{mode=m;render();el("bars").children[j].focus()};
      return b;
    }));
    el("hint").textContent=(order===1?"Lower":"Higher")+" is better. Select any row to inspect both runs."+
      (metric==="glance_ms"?" Expected wait measures time until the next ID from a random instant between the first and last IDs.":"");
    const i=Number(el("repeat").value);
    showRecord(by(mode)[i],by("plain")[i],data);
    playback(by(mode)[i],mode==="plain"?candidate[i]:by("plain")[i]);
  }
  el("repeat").onchange=el("metric").onchange=render;
  el("task").onchange=setTask;
  setStudy(data.studies[0]);
}
function explore(dev,test){
  function draw(){
    const data=el("split").value==="dev"?dev:test;
    const m=el("policy").value, units=Number(el("price").value);
    const delta=data.rows.map(r=>units*(r[m][0]-r.length)+10*(r[m][1]-r.length));
    const win=delta.filter(x=>x<0).length,loss=delta.filter(x=>x>0).length;
    const total=delta.reduce((a,b)=>a+b,0), plain=(units+10)*data.summaries.greedy.calls;
    const percent=100*Math.abs(total)/plain;
    strip("counts",[["Lower cost",win],["Tied",delta.length-win-loss],["Higher cost",loss],["Total change",(total>0?"+":total<0?"−":"")+percent.toFixed(2)+"%"]]);
    const ranked=delta.sort((a,b)=>a-b);
    const largest=Math.max(...ranked.map(Math.abs),1);
    const bars=Array.from({length:120},(_,i)=>{
      const value=ranked[Math.floor((ranked.length-1)*i/119)];
      const b=node("i");b.className=value>0?"more":value===0?"equal":"";
      b.style.height=(value===0?5:8+92*Math.sqrt(Math.abs(value)/largest))+"%";
      b.title=(value/10).toFixed(1)+" positions relative to greedy";
      return b;
    });
    el("curve").replaceChildren(...bars);
    el("label").textContent="Cost per call · "+(units/10).toFixed(1)+" positions";
    el("trade").textContent="The bars sample 120 ordered differences for "+data.sentences+" sentences. Height uses a square-root scale. "+
      (units===5?"This is the policy’s chosen cost model.":"This sensitivity test changes the price of work while holding the drafts fixed.")+
      " The policy abstained on "+data.summaries[m].abstain+" of "+delta.length+" edits.";
  }
  el("price").oninput=el("policy").onchange=el("split").onchange=draw; draw();
}
async function read(name){
  const r=await fetch("./"+name+".json");if(!r.ok)throw Error("Data missing");return r.json();
}
read("metered").then(init).catch(()=>{el("status").textContent="Could not load run records. Try a reload."});
Promise.all([read("metered-dev"),read("metered-replay")]).then(([dev,test])=>explore(dev,test))
  .catch(()=>{el("trade").textContent="Unable to load reference counts."});
