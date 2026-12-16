const $=id=>document.getElementById(id);
const sec=ms=>(ms/1000).toFixed(2)+' s';
const gb=bytes=>(bytes/1e9).toFixed(2)+' GB';
const profiles=new Map();
let worker,real=false,records;

function add(parent,tag,text=''){
  const el=document.createElement(tag);
  el.textContent=text;
  parent.append(el);
  return el;
}

function progress(count,finished){
  $('blocks').replaceChildren();
  for(let i=0;i<count;i++){
    const b=add($('blocks'),'span',i);
    b.className=i<finished?'done':i===finished?'active':'';
    b.title=i===0?'Dense':i%4===3?'Global attention':'Local attention';
  }
}

function controls(busy){
  for(const name of ['demo','real','local','run','forget'])$(name).disabled=busy;
  $('run').disabled=busy||(real&&!$('local').files.length);
  $('stop').hidden=!busy;
  $('forget').hidden=!profiles.has(real);
  $('run').textContent=busy?'Comparing…':profiles.has(real)?'Reuse timings and compare':'Calibrate and compare';
}

function reset(mode){
  real=mode;
  $('demo').setAttribute('aria-pressed',String(!real));
  $('real').setAttribute('aria-pressed',String(real));
  $('local').hidden=!real;
  $('phase').textContent=real?'Local file':'Synthetic';
  $('info').textContent=real?'Open a four-position bank built with --adaptive. The browser reads your file locally.':
    'Test five blocks on synthetic weights at Ergo’s full matrix dimensions. No model download. Results measure your CPU on repeated in-memory data.';
  $('status').textContent='Timings stay in this tab. Real and synthetic profiles are separate.';
  $('result').textContent='Compare the packed queue with the controller.';
  $('detail').textContent='A first run includes calibration. Run again to see the cost with saved choices.';
  for(const id of ['dense','queue','base','auto'])$(id).textContent='—';
  progress(real?0:5,-1);
  controls(false);
}

function finish(){
  worker?.terminate();
  worker=null;
  controls(false);
}
function fail(message){
  finish();
  $('phase').textContent='Stopped';
  $('status').textContent=message;
  $('result').textContent='No verified comparison.';
}
$('demo').onclick=()=>reset(false);
$('real').onclick=()=>reset(true);
$('local').onchange=()=>reset(true);
$('stop').onclick=()=>fail('Stopped by user.');
$('forget').onclick=()=>{profiles.delete(real);reset(real);};
reset(false);

$('run').onclick=()=>{
  reset(real);
  controls(true);
  $('phase').textContent='1 / 2 · Fixed';
  $('status').textContent='Running the fixed packed queue…';
  worker=new Worker(new URL('./adaptive-worker.mjs',import.meta.url),{type:'module'});
  worker.onerror=e=>fail(e.message||'Worker failed.');
  worker.onmessage=({data})=>{
    if(data.error)return fail(data.error);
    if(!data.results){
      const {method,layer,depth,time}=data;
      const next=method==='joined'&&layer===depth-1;
      progress(depth,next?0:layer+1);
      if(next)$('phase').textContent='2 / 2 · Device';
      $('status').textContent=(method==='joined'?'Fixed':method==='learn'?'Learning':'Reusing')+
        ' · Block '+layer+' of '+(depth-1)+' finished in '+sec(time)+'.';
      return;
    }
    const [fixed,auto]=data.results;
    const expected=real&&records&&Object.values(records).find(r=>r.depth===auto.checkpoints.length&&
      String(r.ids)===String(data.ids));
    if(expected&&(JSON.stringify(expected.hashes)!==JSON.stringify(auto.checkpoints.map(s=>s.hashes))||
      JSON.stringify(expected.routes)!==JSON.stringify(auto.checkpoints.slice(1).map(s=>s.routes))))
      return fail('Different from the published reference. Check your file.');
    if(data.record)profiles.set(real,data.record);
    finish();
    const policy=auto.policy;
    $('dense').textContent=policy.packed?'Packed':'Plain';
    $('queue').textContent=policy.queue?'Queue':'Serial';
    $('base').textContent=sec(fixed.ms);
    $('auto').textContent=sec(auto.ms);
    $('phase').textContent='All blocks matched';
    $('result').textContent='All expert routes and output bits agree.'+(expected?' Verified against the published run.':'');
    $('status').textContent=(real?'Local weights':'Synthetic weights')+' · '+auto.checkpoints.length+' blocks · '+
      (auto.stats.wasm/1048576).toFixed(2)+' MiB Wasm. Fixed first, one pass each.';
    $('detail').textContent=(policy.trained.length?'Calibration included '+policy.ms.toFixed(1)+' ms and '+
      (policy.bytes/1e6).toFixed(1)+' MB.':'Reused prior timings without additional probes.')+
      ' The controller took '+Math.abs(fixed.ms-auto.ms).toFixed(1)+' ms '+(fixed.ms>=auto.ms?'less':'more')+' than fixed.';
  };
  worker.postMessage({file:real?$('local').files[0]:null,record:profiles.get(real)});
};

const labels={simd:'Earlier SIMD queue',four:'Packed queue',plain:'Plain queue',fourSerial:'Packed serial',
  plainSerial:'Plain serial',auto:'Calibrate and run',joined:'Grouped reads',reuse:'Reused timings'};
function draw(){
  const key=$('prompt').value,record=records[key],host=record[$('host').value];
  $('bars').replaceChildren();
  const max=Math.max(...Object.values(host.table).map(v=>v.ms));
  for(const [method,v] of Object.entries(host.table)){
    const row=add($('bars'),'div');
    row.className=['auto','reuse'].includes(method)?'row chosen':'row';
    add(row,'strong',labels[method]);
    add(add(row,'div'),'i').style.width=(100*v.ms/max)+'%';
    add(row,'span',gb(v.bytes));
    add(row,'span',sec(v.ms));
  }
  const change=x=>Math.abs(100*x).toFixed(2)+'% '+(x<0?'less':'more')+' time';
  $('finding').textContent=key==='compiler'?'The eight-block test checks feasibility. One pass per method cannot establish a speed advantage.':
    key==='story'?'Reusing decisions took '+change(-host.transfer)+' than grouped reads with a fixed policy. '+
      (host.changed?'The policy changed.':'The controller selected the same schedule.'):
      'Including calibration, the controller took '+change(host.regret)+' than the fastest fixed combination. '+
      'The average includes two passes per method, in opposite orders.';
  $('setup').textContent='Bars show elapsed time. The columns show file payload and time. Building the dual-layout bank took '+
    record.setup.setupSeconds.toFixed(1)+' s and used '+gb(record.setup.bundleBytes)+' on disk.';
}
try{
  records=await (await fetch('./adaptive-ergo.json')).json();
  if(!records.story)$('prompt').querySelector('[value=story]').disabled=true;
  draw();$('host').onchange=$('prompt').onchange=draw;
}catch{$('bars').textContent='Recorded results unavailable. The local test still works.';}
