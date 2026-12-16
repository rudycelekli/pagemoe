import {demoRequests} from './fleet-demo.mjs';
import {run} from './fleet-run.mjs';
import {MiB,sha,verify} from './window-core.mjs';

const el=id=>document.getElementById(id);
const status=s=>{el('status').textContent=s;};
const ms=n=>n.toFixed(1)+' ms';
const mb=n=>(n/1e6).toFixed(2)+' MB';
const names={token:'One at a time · LRU',online:'One at a time · learned',group:'Grouped · LRU',
  retain:'Grouped · retain',predict:'Grouped · retain + predict',
  queue:'Full queue',eager:'First, then queue',guided:'First, then learned queue'};
const cap=()=>parseInt(el('limit').value,10)*MiB;
const count=()=>Number(el('count').value);
const download=()=>mb(count()*(35651584+32768));
const now=()=>performance.now();
let controller;
function slots(values,guess){
  el('slots').replaceChildren();
  el('slots').classList.toggle('more',values.length>4);
  for(const [i,[id,j]] of values.entries()){
    const box=document.createElement('span');
    box.textContent=id==null?'—':'E'+id;
    const small=document.createElement('em');
    small.textContent=id==null?'slot '+(i+1):'block '+(j+1);
    box.append(small);
    if(id!=null)box.className='used';
    if(guess!=null&&id===guess)box.dataset.guess='';
    el('slots').append(box);
  }
}
function config(){
  slots(Array.from({length:2*(cap()/MiB-1)},()=>[]));
  el('terms').textContent='Fetch '+download()+' from Hugging Face. This test uses temporary browser storage and removes the test files when finished.';
  el('run').textContent='Download & test '+count()+' experts';
  el('step').textContent='Before execution';
  el('hot').textContent='';
  el('live').replaceChildren();
  el('progress').firstElementChild.style.width='0%';
  for(const key of ['memory','bytes','scans','useful'])el(key).textContent='—';
  status('One shared limit for the entire bank. No upload or account required.');
}
function prepare(folder,signal){
  return new Promise((resolve,reject)=>{
    const worker=new Worker('fleet-prepare.mjs',{type:'module'});
    function stop(){worker.terminate();signal.removeEventListener('abort',abort);}
    function abort(){stop();reject(Error('Stopped'));}
    if(signal.aborted)return abort();
    signal.addEventListener('abort',abort,{once:true});
    worker.onerror=e=>{stop();reject(Error(e.message||'Preparation failed'));};
    worker.onmessage=({data})=>{
      if(data.status){status(data.status);return;}
      stop();
      if(data.error)reject(Error(data.error));
      else resolve(data);
    };
    worker.postMessage({folder,count:count()});
  });
}
function render({stats:s,hot,slots:values,forecast,n}){
  slots(values,forecast);
  el('step').textContent=n+' / 16 positions';
  el('hot').textContent=hot.length?'Recent scores · '+hot.map(([id,v])=>'E'+id+' '+v.toFixed(2)).join(' / '):'Least recently used eviction';
  el('progress').firstElementChild.style.width=(n/16*100)+'%';
  el('memory').textContent=(s.memory/MiB).toFixed(2)+' MiB';
  el('bytes').textContent=mb(s.bytes);
  el('scans').textContent=s.scans+' / '+s.projections;
  el('useful').textContent=s.useful+' / '+s.guesses;
}
function say(tag,s){
  const p=document.createElement(tag);
  p.textContent=s;
  el('live').append(p);
}
async function start(){
  config();
  controller=new AbortController();
  const {signal}=controller;
  for(const id of ['limit','count','schedule','run'])el(id).disabled=true;
  el('stop').hidden=false;
  const begin=now(),key='pagemoe-bank-'+crypto.randomUUID();
  let root,folder;
  try{
    root=await navigator.storage.getDirectory();
    folder=await root.getDirectoryHandle(key,{create:true});
    const {entries,expected}=await prepare(folder,signal);
    const setup=now()-begin;
    const requests=demoRequests(count()),times={};
    const plain=el('schedule').value,learned=plain==='eager'?'guided':'predict';
    for(const arm of ['token',plain,learned]){
      status('Running '+names[arm]+'…');
      const r=await run(entries,requests,arm,cap(),{signal,progress:render});
      const hashes=await Promise.all(r.ys.map(sha));
      verify(hashes.length===16&&hashes.every((h,i)=>h===expected[i]),'Combined output mismatch');
      times[arm]=r.total;
      say('small',names[arm]+' · '+ms(r.total)+' · '+mb(r.stats.bytes));
      if(arm===learned){
        say('p',(times.token/times[learned]).toFixed(2)+'× vs one at a time. '+(times[plain]/times[learned]).toFixed(2)+'× vs the same schedule without learning.');
        say('small','Unused prefetch '+mb(r.stats.wasted)+'. Setup and reference '+ms(setup)+'. Total including checks '+ms(now()-begin)+'. One pass per method in fixed order.');
      }
    }
    status('Verified all 16 combined outputs on all three methods.');
  }catch(e){status(signal.aborted?'Stopped.':e.message);}
  finally{
    if(folder){
      try{await root.removeEntry(key,{recursive:true});}
      catch{status(el('status').textContent+' Temporary storage cleanup failed.');}
    }
    for(const id of ['limit','count','schedule','run'])el(id).disabled=false;
    controller=null;
    el('stop').hidden=true;
  }
}
el('count').onchange=el('schedule').onchange=el('limit').onchange=config;
el('run').onclick=start;
el('stop').onclick=()=>controller?.abort();
config();
if(navigator.storage?.getDirectory&&crypto.randomUUID)el('run').disabled=false;
else status('Use a recent Chrome browser with site storage enabled.');

function route(routes,offset){
  const tile=routes.slice(offset,offset+4),ids=tile.flat();
  el('route').replaceChildren();
  for(const id of ids){
    const box=document.createElement('span');
    box.textContent=id;
    if(ids.indexOf(id)!==ids.lastIndexOf(id))box.className='shared';
    el('route').append(box);
  }
  el('note').textContent=ids.length+' projections use '+new Set(ids).size+' distinct experts. Grouping avoids '+(ids.length-new Set(ids).size)+' repeat scans.';
  for(const b of el('tiles').children)b.setAttribute('aria-pressed',String(Number(b.dataset.offset)===offset));
}
async function show(){
  const data=await (await fetch('fleet.json')).json();
  function update(){
    const d=data[el('choice').value],a=d.arms;
    el('quote').textContent='“'+d.text+'”';
    el('lead').textContent=d.bank+' experts shared '+(a.predict.memory/MiB).toFixed(2)+' MiB of Wasm memory. Grouping with prediction ran '+(a.token.total/a.predict.total).toFixed(2)+'× as fast as processing positions separately.';
    if(a.eager){
      const ratio=a.group.total/a.eager.total;
      el('lead').textContent=d.bank+' experts shared '+(a.eager.memory/MiB).toFixed(2)+' MiB of Wasm memory. Returning the first position separately and queuing the rest ran '+ratio.toFixed(2)+'× as fast as grouping four positions at a time.';
    }
    el('table').replaceChildren();
    for(const [key,name] of Object.entries(names)){
      if(!a[key])continue;
      const r=a[key],row=el('table').insertRow();
      if(key===(a.eager?'eager':'predict'))row.className='highlight';
      for(const text of [name,ms(r.first),ms(r.total),mb(r.bytes),r.scans,r.guesses?r.useful+' / '+r.guesses:'—'])row.insertCell().textContent=text;
    }
    const candidate=a.guided??a.predict,delta=candidate.total/(a.eager??a.group).total-1;
    el('outcome').textContent='Adding learned retention and prediction to '+(a.guided?'the first-position queue':'grouping')+' took '+(Math.abs(delta)*100).toFixed(1)+'% '+(delta>0?'more':'less')+' time. Unused prefetch cost '+mb(candidate.wasted)+'. All combined outputs matched exactly.';
    el('tiles').replaceChildren();
    for(let i=0;i<d.routes.length;i+=4){
      const button=document.createElement('button');
      button.dataset.offset=i;
      button.textContent=i+1===d.routes.length?String(i+1):(i+1)+'–'+Math.min(i+4,d.routes.length);
      button.onclick=()=>route(d.routes,i);
      el('tiles').append(button);
    }
    route(d.routes,0);
  }
  el('choice').onchange=update;
  update();
}
show().catch(()=>{el('lead').textContent='Could not load the hosted measurements.';});
