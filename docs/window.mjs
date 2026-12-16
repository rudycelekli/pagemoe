import {probe} from './expert-source.mjs';
import {measure,MiB,sha,verify} from './window-store.mjs';
import {plan} from './window-core.mjs';
import {candidates,choose,options} from './window-policy.mjs';

const el=id=>document.getElementById(id);
const ms=x=>x.toFixed(1)+' ms',mb=x=>(x/1e6).toFixed(2)+' MB',mib=x=>(x/MiB).toFixed(2)+' MiB';
const now=()=>performance.now();
const filename='pagemoe-ergo-40-67ab3026.pmx';
const terms=el('terms').textContent;
const labels={small:'One slot at 3 MiB',whole:'Whole file',progressive:'Progressive load',serial:'One read slot',overlap:'Two read slots'};
const profiles=new Map();
const budget=()=>Number(el('budget').value)*MiB;
const status=text=>{el('status').textContent=text;};
let root,stored,meta,controller;
function draw(limit,name){
  const o=options(name,limit);
  const p=plan(meta.manifest,o.limit,o.serial,o.progressive);
  const n=p.kept===meta.manifest.size?32:p.pinned;
  const slots=p.slots.length-p.pinned;
  el('blocks').replaceChildren();
  for(let i=0;i<32;i++){
    const b=document.createElement('span');
    b.textContent=i+1;
    b.className=i<n?'fixed':i<n+slots?'next':'';
    el('blocks').append(b);
  }
  el('cost').textContent=n+' of 32 blocks stay in memory. '+mb(meta.manifest.size-p.kept)+' to read again per repeat call in this worker.';
}
function controls(busy){
  for(const key of ['file','budget','learn','calls','forget','clear','run'])el(key).disabled=busy;
  el('stop').hidden=!busy;
  el('import').hidden=Boolean(stored);
  el('forget').hidden=!stored;
  el('terms').textContent=stored?'The 20.82 MB file is stored on this device. Each test opens a new worker. No weight download needed.':terms;
  const imported=el('file').files.length>0;
  el('run').textContent=busy?'Running…':stored?(el('learn').checked&&!profiles.has(budget())?'Calibrate & run':'Run selected method'):
    imported?'Store local file & run':'Download, store & run';
}
function ready(){
  controls(false);
  el('amount').textContent=el('budget').value+' MiB';
  const profile=el('learn').checked?profiles.get(budget()):null;
  const {name}=choose(meta.manifest,budget(),profile,Number(el('calls').value));
  draw(budget(),name);
  el('state').textContent='Plan';
  for(const id of ['first','memory','total','reads'])el(id).textContent='—';
  el('receipt').hidden=true;
  el('method').textContent='Plan · '+labels[name];
  status(profile?'Using calibration from this session.':el('learn').checked?
    'Tests each method twice with input 83, then checks separate inputs.':'One call uses a small window. Repeat calls keep as many weights as the limit allows.');
}
function download(entry,signal){
  return new Promise((resolve,reject)=>{
    const worker=new Worker('window-prepare.mjs',{type:'module'});
    const done=e=>{
      worker.terminate();
      signal.removeEventListener('abort',cancel);
      e?reject(Error(e)):resolve();
    };
    const cancel=()=>done('Stopped');
    signal.addEventListener('abort',cancel,{once:true});
    if(signal.aborted)return cancel();
    worker.onmessage=({data})=>data.status?status(data.status):done(data.error);
    worker.onerror=e=>done(e.message||'Cannot prepare this expert');
    worker.postMessage({...meta,entry});
  });
}
async function prepare(signal){
  const file=el('file').files[0];
  if(file)verify(file.size===meta.manifest.size,'Choose the expert 40 .pmx file.');
  const entry=await root.getFileHandle(filename,{create:true});
  try{
    if(file){
      status('Checking and storing the local file…');
      for(const b of meta.manifest.blocks){
        signal.throwIfAborted();
        verify(await sha(await file.slice(b.at,b.at+b.size).arrayBuffer())===b.hash,'Incorrect expert file or damaged block');
      }
      await file.stream().pipeTo(await entry.createWritable(),{signal});
    }else{
      status('Downloading verified weight ranges…');
      await download(entry,signal);
    }
    stored=entry;
    el('file').value='';
  }catch(e){
    // Only discard the new, incomplete file created by this preparation.
    if((await entry.getFile()).size===0)await root.removeEntry(filename);
    throw e;
  }
}
async function execute(name,limit,seeds,signal){
  const values=seeds.map(probe);
  const r=await measure({source:stored,manifest:meta.manifest},values,options(name,limit),signal);
  for(let i=0;i<values.length;i++)verify(await sha(r.outputs[i])===meta.outputs[seeds[i]],'Output mismatch');
  return {...r,limit,outputs:undefined};
}
async function run(){
  const limit=budget(),calls=Number(el('calls').value);
  const begin=now();
  controller=new AbortController();
  const {signal}=controller;
  ready();
  controls(true);
  try{
    if(!stored)await prepare(signal);
    const loaded=now();
    let profile=el('learn').checked?profiles.get(limit):null;
    if(el('learn').checked&&!profile){
      profile={};
      const methods=candidates(meta.manifest,limit);
      let i=0;
      for(const name of [...methods,...methods.slice().reverse()]){
        status('Calibration '+(++i)+' of '+methods.length*2+' · '+labels[name]);
        (profile[name]??=[]).push(await execute(name,limit,[83,83,83],signal));
      }
      profiles.set(limit,profile);
    }
    const calibrated=now();
    const {name,names,scores}=choose(meta.manifest,limit,profile,calls);
    status('Checking fresh inputs with '+labels[name]+'…');
    const r=await execute(name,limit,[117,221,397].slice(0,calls),signal);
    draw(limit,name);
    el('state').textContent='Measured';
    el('memory').textContent=mib(r.memory);
    el('first').textContent=ms(r.first);
    el('total').textContent=ms(r.total);
    el('reads').textContent=mb(r.bytes.reduce((s,n)=>s+n,0));
    el('method').textContent='Selected · '+labels[name];
    el('receipt').hidden=false;
    el('receipt').textContent=(scores?'Calibration averages for this target · '+names.map((v,i)=>labels[v]+' '+ms(scores[i])).join(' / ')+'. ':'Default policy. ')+
      'Preparation '+ms(loaded-begin)+', calibration '+ms(calibrated-loaded)+', total including checks '+ms(now()-begin)+'.';
    status('Verified '+(calls*8192).toLocaleString()+' output values.'+(scores?' Within 3% of the fastest time, the simpler method wins.':''));
  }catch(e){status(signal.aborted?'Stopped.':e.message);}
  finally{controls(false);controller=null;}
}
async function init(){
  meta=await (await fetch('window-manifest.json')).json();
  root=await navigator.storage.getDirectory();
  try{stored=await root.getFileHandle(filename);}
  catch(e){if(e.name!=='NotFoundError')throw e;}
  el('budget').oninput=el('learn').onchange=el('calls').onchange=el('file').onchange=ready;
  el('clear').onclick=()=>{el('file').value='';ready();};
  el('run').onclick=run;
  el('stop').onclick=()=>controller?.abort();
  el('forget').onclick=async()=>{
    controls(true);
    try{
      await root.removeEntry(filename);
      stored=null;
      profiles.clear();
      ready();
      status('Stored expert removed.');
    }catch(e){controls(false);status(e.message);}
  };
  ready();
}
init().catch(()=>{el('run').textContent='Local storage unavailable';status('Try a recent Chrome window with site storage enabled.');});

async function showResults(){
  const studies=await (await fetch('window.json')).json();
  const arms={raw:'Raw · full',rawLate:'Raw · late scale',rawSmall:'Raw · 3 MiB',paired:'Compact · full',
    progressive:'Compact · progressive',serial:'Compact · one slot',windowed:'Compact · two slots',hybrid:'Compact · 16 MiB'};
  function row(parent,items,style=''){
    const r=el(parent).insertRow();
    r.className=style;
    items.forEach(x=>{r.insertCell().textContent=x;});
  }
  function change(){
    const s=studies[el('panel').value],a=s.arms,b=a[s.best],w=a.windowed;
    el('results').replaceChildren();
    el('cases').replaceChildren();
    el('findings').textContent='Two slots delivered '+s.ratio.toFixed(2)+'× the first-output speed of the fastest raw method overall. Against the fastest raw method in each case, two slots won '+s.wins+' of '+s.n+'. Every output matched the reference.';
    for(const [key,label] of Object.entries(arms)){
      const x=a[key];
      row('results',[label,ms(x.first),ms(x.p95),ms(x.total),mib(x.memory),mb(x.bytes)],key==='windowed'?'focus':'');
    }
    for(const c of s.cases){
      const prefix=c.layer===1?c.scenario:'Layer '+c.layer;
      row('cases',[prefix+' / '+c.expert,ms(Math.min(c.first.raw,c.first.rawLate,c.first.rawSmall)),
        ms(c.first.windowed),c.ratio.toFixed(2)+'×'],c.ratio<=1?'slow':'');
    }
    el('limits').textContent='Including initial conversion, hashing and storage, first outputs took '+ms(w.first+w.install)+' for two slots and '+ms(b.first+b.install)+' for '+arms[s.best]+'. These times exclude the network.';
  }
  el('panel').onchange=change;
  change();
}
showResults().catch(()=>{el('findings').textContent='Could not load the hosted measurements.';});
