import {base,source} from './codec-model.mjs';
const $=id=>document.getElementById(id);
const {browser,tiles,free}=await (await fetch('codec.json')).json();
const mb=n=>(n/1e6).toFixed(1);
const label=k=>Array.from($('format').options).find(o=>o.value===k).text;
$('weights').href=base+source[0][0];
$('tokens').href=base+source[1][0];
function row(table,values){
  const r=$(table).insertRow();
  for(const v of values)r.insertCell().textContent=v;
  return r;
}
const rows={};
for(const {value:k} of $('format').options){
  const v=browser[k];
  rows[k]=row('scores',[label(k),mb(v.bytes),v.matched+'/'+v.count,v.nll.toFixed(3),Math.round(v.first),v.rate.toFixed(2)]);
}
for(const v of tiles)row('tiles',[v.bits+.25,8*v.bits+2,v.wins+'/24',(100*v.reduction).toFixed(2)+'%',(v.projected/1e9).toFixed(2)+' GB']);
free.prompts.forEach((prompt,i)=>$('question').add(new Option(prompt,i)));
function replay(){
  $('answers').replaceChildren();
  for(const key of ['8-0','4-1','4-2','4-0']){
    const div=document.createElement('div'),answer=document.createElement('b');
    answer.textContent=free.formats[key].answers[Number($('question').value)];
    div.append(label(key),answer);
    $('answers').append(div);
  }
}
$('question').onchange=replay;
replay();
let worker,ready=false;
function update(){
  const k=$('format').value,v=browser[k],share=100*v.bytes/browser['8-0'].bytes;
  for(const [id,r] of Object.entries(rows))r.classList.toggle('active',id===k);
  $('label').textContent=label(k);
  $('size').textContent=mb(v.bytes);
  $('kept').textContent=v.matched+'/'+v.count;
  $('saving').textContent=(100-share).toFixed(1)+'% smaller';
  $('bar').style.width=share+'%';
  $('method').textContent=k==='8-0'?'Source model':k==='4-2'?'Eight half-scale switches':k.endsWith('-1')?'One scale, eight switches':'Two independent scales';
  $('about').textContent=k==='8-0'?'The 8-bit reference matched the Python decoder on all six prompts.':
    k==='4-2'?'Each switch halves the scale. This simpler method matched 42 reference choices, compared with 39 for Switch and 36 for Pair.':
    'At this size, Switch matched '+browser[k[0]+'-1'].matched+' reference choices and Pair matched '+browser[k[0]+'-0'].matched+'.';
  $('quality').textContent=k==='8-0'?'Reference for this experiment.':'The answers can change.';
  $('warning').textContent=Number(k[0])<4?'Severe quality loss. Expect incoherent replies.':'';
  $('run').textContent=ready?'Run again':$('files').files.length?'Load local files & run':'Download 147 MB & run';
}
function busy(flag){
  for(const id of ['run','count','format','files','prompt','clear'])$(id).disabled=flag;
  $('save').disabled=flag||!ready;
}
function reset(message){
  worker?.terminate();worker=null;ready=false;
  $('status').textContent=message||'Ready. Model files stay on this device.';
  $('speed').textContent=$('reply').textContent='';
  busy(false);update();
}
function show(text,times,cached){
  $('reply').textContent=text;
  $('speed').textContent='First prediction '+Math.round(times[0])+' ms'+
    (times.length>1?' · '+((times.length-1)*1000/(times.at(-1)-times[0])).toFixed(2)+' tokens/s':'')+
    (cached===undefined?'':' · '+cached+' cached prefix tokens');
}
function run(){
  $('status').textContent='Running locally…';
  worker.postMessage({prompt:$('prompt').value,count:Number($('count').value)});
}
function receive({data:d}){
  if(d.error){reset(d.error);return;}
  if(d.blob){
    const a=document.createElement('a');
    a.href=URL.createObjectURL(d.blob);a.download='SmolLM2-'+d.format+'.pmq';
    a.click();setTimeout(()=>URL.revokeObjectURL(a.href),30000);
    $('status').textContent='Local archive · '+mb(d.blob.size)+' MB including tokenizer. No prompts saved.';
    busy(false);
  }else if(d.loaded){
    ready=true;
    $('status').textContent='Loaded '+mb(d.bytes)+' MB in '+(d.loadMs/1000).toFixed(1)+' s. Generating…';
    worker.postMessage({prompt:$('prompt').value,count:Number($('count').value)});
    $('run').textContent='Run again';
  }else if(d.status)$('status').textContent=d.status;
  else if(d.result){
    const r=d.result;
    show(r.text||'End of reply.',r.times,r.cached);
    $('status').textContent='Done · '+r.tokens.length+' predictions. Timing excludes model setup.';
    busy(false);
  }else show(d.text,d.times);
}
$('format').onchange=$('files').onchange=()=>reset();
$('clear').onclick=()=>{$('files').value='';reset();};
$('reset').onclick=()=>reset();
$('save').onclick=()=>{busy(true);worker.postMessage({save:true});};
$('run').onclick=()=>{
  if(!$('prompt').value.trim()||$('prompt').value.includes('<|')){
    $('status').textContent='Enter a plain text prompt.';return;
  }
  busy(true);$('reply').textContent=$('speed').textContent='';
  if(ready){run();return;}
  try{
    worker=new Worker('./codec-worker.mjs',{type:'module'});
    worker.onmessage=receive;
    worker.onerror=()=>reset('Worker failed. Reload this page and try again.');
    $('status').textContent='Starting worker…';
    worker.postMessage({load:$('format').value,files:[...$('files').files]});
  }catch(err){reset(err.message);}
};
update();
busy(false);
