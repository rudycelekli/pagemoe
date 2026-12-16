const $=id=>document.getElementById(id);
const seconds=v=>(v/1000).toFixed(2)+' s',gb=n=>(n/1e9).toFixed(2)+' GB';
function element(tag,text,parent){
  const el=document.createElement(tag);
  el.textContent=text;
  parent.append(el);
  return el;
}
let real=false,worker=null;
function reset(){
  $('steps').replaceChildren();
  ['Dense block','Routed block','Routed block'].forEach((label,i)=>{
    const line=element('div','',$('steps'));
    element('b',i,line);
    const main=element('div',label,line);
    element('small','Waiting',main);
    element('span','—',line);
  });
}
function choose(useFile){
  real=useFile;
  reset();
  $('demo').setAttribute('aria-pressed',String(!real));
  $('real').setAttribute('aria-pressed',String(real));
  $('local').hidden=!real;
  $('info').textContent=real?'Use a prompt bank you prepared locally. The file stays on your device. Both runs use the same weights.':
    'Run the full matrix dimensions with two synthetic inputs and repeated test weights. No model download. Allow about 20 seconds on a laptop.';
  $('phase').textContent=real?'Local bank':'Synthetic';
  $('result').textContent='Two runs, one comparison at every block.';
  $('status').textContent=real?'Choose a trusted .pmx file. See the commands below.':'Runs in a browser worker on this device.';
  $('run').disabled=real&&!$('local').files.length;
}
function busy(value){
  for(const id of ['demo','real','local','run'])$(id).disabled=value;
  $('stop').hidden=!value;
}
function finish(message){
  worker?.terminate();worker=null;
  busy(false);
  $('status').textContent=message;
  $('phase').textContent='Stopped';
}
$('stop').onclick=()=>{finish('Stopped. No comparison completed.');reset();};
$('demo').onclick=()=>choose(false);
$('real').onclick=()=>choose(true);
$('local').onchange=()=>choose(true);
choose(false);
$('run').onclick=()=>{
  reset();busy(true);
  $('phase').textContent='1 / 2 · Serial';
  $('status').textContent='Running each expert once per position…';
  $('result').textContent='Checking each weight block before use.';
  const lines=$('steps').children;
  lines[0].className='busy';
  worker=new Worker(new URL('./chain-worker.mjs',import.meta.url),{type:'module'});
  worker.onerror=e=>finish(e.message||'Worker failed');
  worker.onmessage=({data})=>{
    if(data.error){finish(data.error);$('result').textContent='No verified result.';return;}
    if(data.results){
      const [a,b]=data.results;
      finish((real?'Local bank':'Synthetic weights')+' · '+data.ids.length+' positions · '+(b.stats.wasm/1048576).toFixed(2)+' MiB Wasm.');
      const reference=real&&records&&Object.values(records).find(r=>String(r.ids)===String(data.ids));
      const same=reference&&JSON.stringify(reference.hashes)===JSON.stringify(b.checkpoints.map(c=>c.hashes))
        &&JSON.stringify(reference.routes)===JSON.stringify(b.checkpoints.slice(1).map(c=>c.routes));
      if(reference&&!same){
        $('result').textContent='Schedules agree with each other but differ from the public reference. Check your file.';
        $('phase').textContent='Reference mismatch';return;
      }
      $('phase').textContent='All three matched';
      $('result').textContent='All routes and output bits match. Expert scans fell from '+a.stats.scans+' to '+b.stats.scans+
        '. Serial took '+seconds(a.ms)+', queued took '+seconds(b.ms)+'.'+(same?' Also matches all published checkpoints.':'');
      return;
    }
    const s=data.step,i=s.layer,row=lines[i];
    row.className='done';
    row.querySelector('small').textContent='SHA-256 · '+s.hashes[0].slice(0,12)+'…';
    row.querySelector('span').textContent=seconds(s.ms);
    if(i<2)lines[i+1].className='busy';
    else if(data.method==='packedSerial'){
      reset();lines[0].className='busy';
      $('phase').textContent='2 / 2 · Queued';
      $('status').textContent='Sharing reads across positions that chose the same expert…';
    }
  };
  worker.postMessage(real?$('local').files[0]:null);
};

const labels={rawSerial:'Original · serial',rawQueue:'Original · queue',compact:'Compact · queue',
  palette:'Shared scales · queue',packedSerial:'Fully packed · serial',packed:'Fully packed · queue',simd:'Packed · SIMD queue'};
function draw(){
  const d=records[$('prompt').value],rows=d[$('host').value];
  $('bars').replaceChildren();
  for(const [i,[bytes,time]] of rows.entries()){
    const row=element('div','',$('bars'));row.className='row';
    element('strong',labels[d.methods[i]],row);
    element('i','',element('div','',row)).style.width=(100*bytes/rows[0][0])+'%';
    element('span',gb(bytes),row);element('span',seconds(time),row);
  }
  const base=rows[d.methods.indexOf('compact')],last=rows.at(-1);
  const ratio=100*(1-last[1]/base[1]);
  $('finding').textContent=(d.methods.includes('simd')?'With SIMD, the packed queue':'In the pilot, the packed queue')+' cut reads by '+(100*(1-last[0]/base[0])).toFixed(1)+
    '% versus the compact queue. Elapsed time '+(ratio>0?'fell':'rose')+' by '+Math.abs(ratio).toFixed(1)+'%.';
  $('setup').textContent='Two passes per method in reverse order. Preparing all controls took '+d.setup.toFixed(1)+' s and used '+gb(d.size)+
    ' of disk. These are short prefixes on hosted CPUs.';
  $('routes').replaceChildren();
  d.routes.forEach((route,i)=>{
    const area=element('section','',$('routes')),seen=new Set();
    element('small','Block '+(i+1)+' · '+new Set(route.flat()).size+' distinct experts',area);
    const grid=element('div','',area);
    for(const id of route.flat()){
      const el=element('span',id,grid);
      if(seen.has(id))el.className='again';
      seen.add(id);
    }
  });
}
let records;
try{
  records=await (await fetch('chain.json')).json();
  draw();$('prompt').onchange=$('host').onchange=draw;
}catch{$('bars').textContent='Measurements unavailable. The local test is independent of this chart.';}
