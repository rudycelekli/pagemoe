const $=id=>document.getElementById(id);
const mb=b=>(b/1e6).toFixed(2);
const pct=x=>(100*x).toFixed(3)+'%';
function row(target,values,highlight=false){
  const tr=$(target).insertRow();
  for(const v of values)tr.insertCell().textContent=v;
  if(highlight)tr.className='highlight';
}
let worker;
function stop(message){
  worker?.terminate();
  worker=null;
  $('run').disabled=false;$('stop').hidden=true;
  $('status').textContent=message;
}
$('stop').onclick=()=>stop('Stopped. The worker has been unloaded.');
$('run').onclick=()=>{
  $('live').replaceChildren();$('elapsed').textContent='';
  $('run').disabled=true;$('stop').hidden=false;
  $('status').textContent='Starting worker…';
  const start=performance.now();
  try{
    worker=new Worker('expert-live.mjs',{type:'module'});
    worker.onerror=()=>stop('The worker could not run. Try a current desktop browser.');
    worker.onmessage=({data:d})=>{
      if(d.status){$('status').textContent=d.status;return;}
      if(d.error){stop(d.error);return;}
      const {sizes,read,bankRead,errors,changed}=d.result;
      stop('Verified every restored byte. All three exact methods matched all 8,192 output values.');
      const line=(label,v)=>{
        const el=document.createElement('div');
        el.className='line';
        for(const text of [label,v]){
          const span=document.createElement('span');span.textContent=text;el.append(span);
        }
        $('live').append(el);
      };
      line('Table bank · selected',mb(bankRead)+' MB');
      line('Scale index · selected',mb(read)+' MB');
      line('Table bank · stored',mb(sizes.bank)+' MB');
      line('Original',mb(sizes.raw)+' MB');
      line('Exact archive',mb(sizes.exact)+' MB');
      line('Indexed archive',mb(sizes.indexed)+' MB');
      line('Both lossy formats',mb(sizes.adaptive)+' MB each');
      line('Fixed 3 / 3 error',pct(errors.fixed));
      line('Adaptive error',pct(errors.adaptive));
      $('elapsed').textContent=changed+'/128 pages changed precision · '+((performance.now()-start)/1000).toFixed(1)+' s including downloads, fitting and checks. Synthetic probe.';
    };
    worker.postMessage('go');
  }catch(e){stop(e.message);}
};
const data=await (await fetch('expert.json')).json();
const {totals:t}=data;
$('original').textContent=mb(t.rawBytes);
$('lossless').textContent=mb(t.exactBytes);
for(const [key,title] of Object.entries({rawBytes:'Original',lossyBytes:'Lossy · 3-bit average',exactBytes:'Exact · shared tables',localBytes:'Exact · local tables',zstdBytes:'Exact · Zstandard'})){
  const caption=document.createElement('div'),meter=document.createElement('div'),fill=document.createElement('i');
  caption.className='line cap';
  for(const value of [title,mb(t[key])+' MB']){
    const span=document.createElement('span');span.textContent=value;caption.append(span);
  }
  meter.className='meter'; fill.style.width=100*t[key]/t.rawBytes+'%';
  if(key==='exactBytes')fill.className='focus';
  meter.append(fill);$('meters').append(caption,meter);
}
$('cost').textContent='The shared decoder preserved every weight byte and output bit. Median computation rose from '+data.rawMs.toFixed(1)+' to '+data.exactMs.toFixed(1)+' ms per expert.';
function chooseStudy(){
  const s=data[$('study').value];
  $('reads').replaceChildren();
  $('method').textContent=$('study').value==='bank'?
    'A neuron’s scale rank selects its up table. Each down pair uses the table that best fits its values.':
    'The low four bits of each original scale choose the table for its group of weights.';
  for(const [k,v] of Object.entries(s.cases))row('reads',[k,mb(v.raw),mb(v.rawRead),mb(v.zstdRead),mb(v.read),'8/8 exact']);
  $('follow').textContent='Median processing time was '+s.ms.toFixed(1)+' ms per expert versus '+s.rawMs.toFixed(1)+' ms for raw weights. Storage across '+s.unique+' experts was '+mb(s.stored)+' MB with shared tables and '+mb(s.zstd)+' MB with indexed Zstandard.';
  if(s.overlap.length)$('follow').textContent+=' Training overlap includes expert '+s.overlap.join(', ')+'.';
}
$('study').onchange=chooseStudy;chooseStudy();
const names={fixed:'3 / 3',protect_up:'4 / 2',protect_down:'2 / 4',adaptive:'Adaptive',rotated:'Rotated allocation'};
function update(){
  const v=data.routed[$('prompt').value];
  $('trade').replaceChildren();
  for(const [k,title] of Object.entries(names))row('trade',[title,pct(v[k].nmse),v[k].cosine.toFixed(6)],k==='adaptive');
  const best=Object.keys(names).sort((a,b)=>v[a].nmse-v[b].nmse)[0];
  $('highlight').textContent=names[best]+' had the lowest combined error on this prompt.';
}
$('summary').textContent='Adaptive precision reduced error versus 3 / 3 on '+data.individualWins+' of 24 individual calls. After combining experts, it beat the best fixed split on '+data.wins+' of 3 prompts.';
$('prompt').onchange=update;update();
