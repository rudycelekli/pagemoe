"use strict";
const by=id=>document.getElementById(id);
const names={dense:"Original",raw:"Raw cache",packed:"Compressed cache",one:"1 read",sixteen:"16 reads",wide:"128 reads",runs:"Uncapped reads",combined:"Compressed + 16",raw128:"Raw + 128",packed128:"Compressed + 128"};
const element=(tag,text)=>{
  const el=document.createElement(tag);
  el.textContent=text;
  return el;
};
function row(id,cols,selected=false){
  const r=element("tr","");
  if(selected)r.className="selected";
  r.append(...cols.map(c=>element("td",c)));
  by(id).append(r);
}
function bar(label,item){
  const line=element("div",""),meter=element("div","");
  meter.className="meter";
  const amounts=[item.mean_warm_mib,item.reused_mib,item.skipped_mib];
  for(const value of amounts){
    const span=element("span","");
    span.style.width=value/256*100+"%";
    meter.append(span);
  }
  line.append(element("small",label+" · "+amounts.map(a=>a.toFixed(1)).join(" / ")+" MiB"),meter);
  by("bars").append(line);
}
function load(data){
  const link=d=>"https://github.com/rudycelekli/pagemoe/actions/runs/"+d.run+"/job/"+d.job;
  function draw(){
    const trial=data[by("experiment").value],group=by("group").value;
    const m=by("method").value,methods=trial.summary[group],v=methods[m],ref=methods.dense;
    by("job").href=link(trial);
    by("read").textContent=v.mean_warm_mib.toFixed(1)+" MiB";
    by("calls").textContent=v.mean_warm_reads.toFixed(1);
    by("time").textContent=v.warm_ms.toFixed(1)+" ms";
    by("bars").replaceChildren();
    bar("Original",ref);
    if(m!=="dense")bar(names[m],v);
    const delta=100*(v.warm_ms/ref.warm_ms-1);
    by("outcome").textContent=m==="dense"?"The original implementation reads both matrices in full.":
      "Compared with the original, this requested "+(100*(1-v.mean_warm_mib/256)).toFixed(1)+"% fewer bytes. Median repeat time was "+Math.abs(delta).toFixed(1)+"% "+(delta>0?"longer":"shorter")+".";
    by("cost").textContent="Cache payload "+v.mean_held_mib.toFixed(2)+" MiB. All "+(group==="single"?35:7)+" results matched the original bit for bit on this host.";
    by("table").replaceChildren();
    for(const [key,r] of Object.entries(methods))
      row("table",[names[key],r.mean_warm_mib.toFixed(1),r.first_ms.toFixed(1),r.warm_ms.toFixed(1),(r.all_ms/1000).toFixed(2)],key===m);
  }
  function choose(){
    const id=by("experiment").value;
    by("method").replaceChildren(...Object.keys(data[id].summary.single).map(k=>new Option(names[k],k)));
    by("method").value=id==="shared"?"wide":"packed128";
    draw();
  }
  by("experiment").onchange=choose;
  by("method").onchange=by("group").onchange=draw;
  choose();
  const total=data.traffic.one_position_bytes,c=data.traffic.components;
  const gb=n=>(n/1e9).toFixed(2)+" GB";
  by("total").textContent=gb(total)+" in one uncached pass";
  by("remaining").textContent=gb(total-c.shared_down);
  for(const [label,value] of [["Attention",c.attention],["Routed up",c.routed_up],["Routed down",c.routed_down],
      ["Shared up",c.shared_up],["Shared down",c.shared_down],["Output head",c.head],["First feed-forward block",c.dense_ffn],["Other",c.gates+c.other]]){
    const line=element("div",""),b=element("div","");
    line.className="line";b.className="bar";b.style.width=100*value/c.attention+"%";
    line.append(element("span",label),element("b",gb(value)));
    by("breakdown").append(line,b);
  }
  const codec={raw:"NumPy",expand:"Raw BF16 (C)",packed:"PageMoE",zstd:"Zstandard",shuffle:"Shuffled Zstandard"};
  for(const [key,title] of Object.entries(codec)){
    const r=data.attention.summary.attention[key];
    row("codec",[title,(r.stored_bytes/2**20).toFixed(2),(100*r.savings).toFixed(2)+"%",r.median_restore_ms.toFixed(2)]);
  }
  by("attention").href=link(data.attention);
  by("study").hidden=false;
  by("status").textContent="";
}
fetch("common.json").then(r=>r.json()).then(load).catch(()=>{
  by("status").textContent="Could not load the measurements. Refresh or open the methods link.";
});
