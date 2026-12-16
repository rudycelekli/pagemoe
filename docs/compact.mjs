const el=id=>document.getElementById(id);
const ms=n=>n.toFixed(2)+' ms';
const mb=n=>(n/1e6).toFixed(2)+' MB';
const ratio=n=>n.toFixed(2)+'×';
const percent=n=>(100*n).toFixed(1)+'%';
const median=a=>{
  const v=a.slice().sort((a,b)=>a-b);
  return (v[2]+v[3])/2;
};
const prompts={
  queue:'Implement a queue with two stacks in Python.',
  violin:'A violinist found a train ticket under the door.',
  sky:'¿Por qué cambia el color del cielo al atardecer?'
};
function row(parent,values,style=''){
  const tr=parent.insertRow();
  tr.className=style;
  for(const v of values)tr.insertCell().textContent=v;
}
async function chart(){
  const {map}=await (await fetch('compact-map.json')).json();
  const ctx=el('map').getContext('2d');
  let kept=0;
  for(let i=0;i<4096;i++){
    const live=(map[i>>>5]>>>(i&31))&1;
    kept+=live;
    ctx.fillStyle=live?'#bcfd79':'#527067';
    ctx.fillRect((i%128)*4,(i>>>7)*4,3,3);
  }
  el('removed').textContent=(4096-kept).toLocaleString();
  el('retained').textContent=kept.toLocaleString();
}
async function report(){
  const studies=await (await fetch('compact.json')).json();
  const names={
    raw:'Raw',rawLate:'Raw + late scale',column:'Reorder only',prune:'Remove neurons',
    compact:'Remove + pack',late:'Pack + late scale',paired:'Pack + late scale + pairs'
  };
  function update(){
    const phase=el('phase').value,method=phase?'paired':'compact';
    const routed=studies[phase+'routed'],r=routed.total;
    el('passes').textContent=phase?'five':'four';
    el('result').textContent=ratio(r.ratio)+' warm speed vs raw across three prompts. '+(phase?'Paired decoding':'Compaction')+' won '+r.wins+' of '+r.n+' calls. Every output matched bit for bit.';
    const k=el('group').value,g=routed.groups[k];
    el('question').textContent='“'+prompts[k]+'”';
    el('timing').replaceChildren();
    for(const m of Object.keys(g.warm)){
      row(el('timing'),[names[m],ms(g.warm[m]),ratio(g.warm.raw/g.warm[m]),mb(g.read[m]),g.n+'/'+g.n+' exact'],m===method?'good':'');
    }
    el('cold').textContent='Conversion costs time. Across '+r.unique+' distinct experts, setup and the first call took '+(r.first[method]/1000).toFixed(2)+' s compact versus '+(r.first.raw/1000).toFixed(2)+' s raw. The execution files used '+percent(1-r.bytes/r.raw)+' less space.';
  }
  el('phase').onchange=el('group').onchange=update;
  update();
  function panel(){
    const name=el('panel').value,depth=studies[name],d=depth.total;
    const method=name==='depth'?'compact':'paired';
    const label=method==='paired'?'Paired decoding':'Compaction';
    const scale=Math.max(1,Math.ceil(Math.max(...Object.values(depth.groups).map(g=>100*g.removed/g.neurons))));
    el('ids').textContent=name==='paired-fresh'?'63 and 204':'11 and 173';
    el('scale').textContent='Scale runs from 0 to '+scale+'% with a one-pixel minimum.';
    el('general').textContent=percent(d.removed/d.neurons)+' of neurons were disconnected here. '+label+' won '+d.wins+' of '+d.n+' warm calls against raw ('+ratio(d.ratio)+' overall). '+(name==='paired-fresh'?(depth.passed?'It beat both raw controls and the earlier compact kernel in total.':'It missed the predeclared speed target.'):'');
    for(const id of ['plot','ticks','depthRows','controls'])el(id).replaceChildren();
    for(const m of Object.keys(d.warm)){
      row(el('controls'),[names[m],ms(d.warm[m]),ms(d.p95[m]),ms(d.first[m])],m===method?(d.ratio>1?'good':'loss'):'');
    }
    for(const [key,g] of Object.entries(depth.groups)){
      const bar=document.createElement('div');
      bar.style.height='max(1px,'+percent(100*g.removed/g.neurons/scale)+')';
      if(g.ratio<1)bar.className='loss';
      bar.title='Layer '+key+' · '+percent(g.removed/g.neurons)+' removed · '+ratio(g.ratio);
      el('plot').append(bar);
      const tick=document.createElement('span');
      tick.textContent=key;
      el('ticks').append(tick);
    }
    for(const c of depth.calls)row(el('depthRows'),[c.layer+' / '+c.expert,percent(c.removed/4096),
      ms(c.warm.raw),ms(c.warm[method]),c.ratio.toFixed(3)+'×'],c.ratio>1?'good':'loss');
  }
  el('panel').onchange=panel;
  panel();
}

let worker,saved;
function finish(message){
  worker?.terminate();
  worker=null;
  for(const id of ['run','file','clear','seed'])el(id).disabled=false;
  el('stop').hidden=true;
  el('status').textContent=message;
}
function reset(){
  el('save').hidden=true;
  el('estimate').hidden=true;
  el('uses').onchange=null;
  saved=null;
  el('elapsed').textContent='';
  el('live').replaceChildren();
  const file=el('file').files[0];
  el('run').textContent=file?'Test saved expert':'Download 35.7 MB & test';
  el('status').textContent=file?'Local file selected. No weights will be downloaded.':'Fetches four verified ranges from Hugging Face on request. No model upload. The test temporarily holds multiple copies.';
}
el('file').onchange=el('seed').onchange=reset;
el('clear').onclick=()=>{el('file').value='';reset();};
el('stop').onclick=()=>finish('Stopped. No results recorded.');
el('save').onclick=()=>{
  const link=document.createElement('a');
  link.href=URL.createObjectURL(saved);
  link.download='ergo-layer1-expert40.pmx';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),30000);
};
function line(label,value){
  const div=document.createElement('div');
  div.className='line';
  for(const v of [label,value]){
    const span=document.createElement('span');
    span.textContent=v;
    div.append(span);
  }
  el('live').append(div);
}
el('run').onclick=()=>{
  reset();
  for(const id of ['run','file','clear','seed'])el(id).disabled=true;
  el('stop').hidden=false;
  el('status').textContent='Starting worker…';
  try{
    worker=new Worker('compact-worker.mjs',{type:'module'});
    worker.onerror=()=>finish('Could not run the browser worker.');
    worker.onmessage=({data})=>{
      if(data.status){el('status').textContent=data.status;return;}
      if(data.error){finish(data.error);return;}
      const {raw,compact}=data.results;
      if(raw)line('Warm speed vs raw',ratio(median(raw.ms)/median(compact.ms)));
      const compare=f=>(raw?f(raw)+' → ':'')+f(compact);
      line('Warm median',compare(x=>ms(median(x.ms))));
      line('Setup + first',compare(x=>ms(x.setup+x.first)));
      line('Layout size',compare(x=>mb(x.size)));
      line('Logical reads',compare(x=>mb(x.read)));
      line('Wasm memory',compare(x=>mb(x.memory)));
      el('elapsed').textContent=(raw?'Raw → compact. ':'Compact only. ')+'Six warm passes. Total including loading and verification '+(data.elapsed/1000).toFixed(2)+' s.';
      if(raw){
        const estimate=()=>{
          const n=Number(el('uses').value);
          const predicted=x=>x.setup+x.first+(n-1)*median(x.ms);
          const a=predicted(raw),b=predicted(compact);
          const best=Math.abs(a-b)<0.01?'Too close to call.':a<b?'Raw is quicker.':'Compact is quicker.';
          el('advice').textContent=best+' Estimated total on this device is '+ms(a)+' raw vs '+ms(b)+' compact.';
        };
        el('uses').onchange=estimate;
        estimate();
        el('estimate').hidden=false;
      }
      saved=data.saved;
      el('save').hidden=!saved;
      finish('Verified all 8,192 outputs on every pass '+(raw?'against the original calculation.':'against the reference digest.'));
    };
    worker.postMessage({file:el('file').files[0],seed:Number(el('seed').value)});
  }catch(e){finish(e.message);}
};
chart().catch(()=>{el('removed').textContent='Unavailable';});
report().catch(()=>{el('result').textContent='Could not load the recorded trial.';});
