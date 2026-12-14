"use strict";
const $ = id => document.getElementById(id);
const label = {plain:"PageMoE · auto", resident:"Resident blocks",draft:"Adaptive draft",fixed:"Resident + fixed",joint:"Resident + adaptive",llama:"llama.cpp", "llama-draft":"llama.cpp + draft"};
const sec = n => (n/1000).toFixed(2)+" s";
const fmt = {total_ms:sec,first_ms:sec,p95_gap_ms:sec,decode_tps:n=>n.toFixed(3),
  storage_read_bytes:n=>(n/1e9).toFixed(2)+" GB",peak_rss_bytes:n=>(n/2**30).toFixed(2)+" GiB",load_s:n=>n.toFixed(2)+" s"};
function element(tag, text=""){
  const el=document.createElement(tag);el.textContent=text;return el;
}
function render(report){
  let task="count", mode="joint";
  function update(){
    const metric=$("metric").value, rows=report.tasks[task];
    const find=key=>rows.find(r=>r.mode===key);
    if(!find(mode))mode="joint";
    const selected=find(mode), base=find("plain")||find("joint");
    $("scope").textContent=task==="count"?"The default llama.cpp AMX allocation failed here. Select the retry for a matched comparison on a different VM.":task==="paired-count"?"New VM · llama.cpp repacking disabled. Compare both llama.cpp modes with the joint PageMoE run on this machine.":"Separate VM · configurations ran in reverse order.";
    for(const name of Object.keys(report.tasks))$(name).setAttribute("aria-pressed",String(name===task));
    $("prompt").textContent=base.prompt;
    $("legend").style.display=metric==="total_ms"?"flex":"none";
    const max=Math.max(...rows.map(r=>r[metric]))||1;
    const bars=$("bars");bars.replaceChildren();
    for(const key of Object.keys(label)){
      const r=find(key);
      if(!r)continue;
      const button=element("button"),track=element("i");
      button.setAttribute("aria-pressed",String(key===mode));
      const split=metric==="total_ms"?[r.first_ms,r.total_ms-r.first_ms]:[r[metric]];
      for(const n of split){const part=element("b");part.style.width=100*n/max+"%";track.append(part)}
      button.append(element("span",label[key]),track,element("strong",fmt[metric](r[metric])));
      button.onclick=()=>{mode=key;update();bars.children[Object.keys(label).filter(k=>find(k)).indexOf(key)].focus()};
      bars.append(button);
    }
    const best=rows.reduce((a,b)=>(metric==="decode_tps"?a[metric]>b[metric]:a[metric]<b[metric])?a:b);
    $("note").textContent=label[best.mode]+" recorded the "+(metric==="decode_tps"?"highest":"lowest")+" value on this prompt. "+
      (JSON.stringify(selected.ids)===JSON.stringify(base.ids)?"The selected output matches all eight PageMoE reference IDs.":"The selected token IDs differ from the PageMoE reference.");
    $("name").textContent=label[mode];
    $("job").href="https://github.com/rudycelekli/pagemoe/actions/runs/"+report.runs[task]+"/job/"+report.jobs[task];
    const summary=$("summary");summary.replaceChildren();
    for(const [title,k] of [["First token","first_ms"],["Total","total_ms"],["Decode tok/s","decode_tps"],["Peak RSS","peak_rss_bytes"],["Storage reads","storage_read_bytes"]]){
      const cell=element("span");cell.append(element("small",title),element("b",fmt[k](selected[k])));summary.append(cell);
    }
    $("answer").textContent=selected.output;
    $("ids").textContent="IDs · "+selected.ids.join("  ");
    $("clock").textContent="Seconds from request · "+selected.token_ms.map(n=>(n/1000).toFixed(2)).join(" → ");
    const s=selected.speculative,c=selected.window?.residency;
    $("explain").textContent=(s?s.accepted+" of "+s.drafted+" draft tokens accepted over "+s.passes+" target decode passes. ":"")+
      (c?(c.peak_bytes/2**30).toFixed(2)+" GiB of packed weights retained at peak. ":"")+
      (selected.server?"GGUF · llama.cpp b13171. ":"MLX 4-bit · PageMoE. ");
    const proof=report.frontier[task], dots=$("dots");dots.replaceChildren();
    for(const mark of proof.mask){
      const dot=element("b",mark==="-"?"×":mark);
      dot.className=mark==="+"?"match":mark==="-"?"miss":"unknown"; dots.append(dot);
    }
    const [lo,hi]=proof.scans_by_max_draft["5"];
    function simulate(){
      const parse=s=>{const [a,b=1]=s.split("/").map(Number);return a/b};
      const [low,high]=proof.break_even[$("depth").value].map(parse);
      const price=Number($("price").value)/100;
      $("units").textContent=(price*100).toFixed(0)+" units";
      const outcome=price<low?"Every compatible trace saves work.":price>high?"Every compatible trace costs more.":
        low===high?"This setting breaks even.":"The trace cannot establish a strict win or loss.";
      $("verdict").textContent=outcome+" Break-even cost per guess · "+(100*low).toFixed(1)+
        (low===high?"":" to "+(100*high).toFixed(1))+" units.";
    }
    $("price").oninput=$("depth").onchange=simulate;simulate();
    $("bound").textContent="With up to five proposals per pass, the minimum compatible with this trace is "+
      (lo===hi?lo:lo+"–"+hi)+" target decode passes. The joint policy used "+find("joint").speculative.passes+
      ". This counts scans only. It does not estimate wall time.";
  }
  for(const key of Object.keys(report.tasks))$(key).onclick=()=>{task=key;update()};
  $("metric").onchange=update;update();
}
fetch("./duel.json").then(r=>r.json()).then(render).catch(()=>{$("note").textContent="Measurements unavailable. See the study link below."});
