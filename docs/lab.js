const $=id=>document.getElementById(id);
function text(id,s){$(id).textContent=s}
const fmt=n=>n.toLocaleString('en-US');
function draw(id,groups,count){
  const c=$(id),ctx=c.getContext('2d'), height=c.height/groups.length;
  ctx.clearRect(0,0,c.width,c.height);
  const cols=count===4096?256:128;
  const rows=count/cols, w=c.width/cols,h=(height-10)/rows;
  groups.forEach((active,index)=>{
    const live=new Set(active);
    for(let j=0;j<count;j++){
      const on=live.has(j);
      ctx.fillStyle=on?'#bcfd79':'#35544c';
      if(!on)ctx.fillRect(j%cols*w,index*height+Math.floor(j/cols)*h,w-1,h-1);
    }
    ctx.fillStyle='#bcfd79';
    for(const j of active)ctx.fillRect(j%cols*w,index*height+Math.floor(j/cols)*h-1,w,h+2);
  });
}
const examples=[{"prompt": "Once upon a time, there was a little robot who", "token": " who", "text": " lived in a big, dark room. The robot was very sad because it was all alone. It wanted to find a friend to play with", "first": [[432, 549, 825, 1029, 1402, 1661, 1709, 1963], [217, 839, 1193, 1367, 1409, 1438, 1499, 1862], [6, 453, 599, 688, 998, 1297, 1596, 1790], [792, 971, 1095, 1548, 1553, 1658, 1831], [130, 384, 512, 517, 589, 1126, 1216, 1325]]}, {"prompt": "The cat looked inside the box and", "token": " and", "text": " saw a big, scary cat. The cat wanted to eat the cat, so it tried to escape. The cat jumped and tried to catch", "first": [[14, 201, 621, 703, 941, 1046, 1553, 1617], [101, 188, 203, 640, 774, 1203, 1629, 1867], [261, 484, 694, 1439, 1773, 1848, 1863, 2021], [44, 192, 965, 1302, 1460, 1658], [134, 267, 299, 893, 1382, 1509, 1713, 1722]]}, {"prompt": "One day, Lily found a magic key.", "token": ".", "text": " She did not know what it was for. She wanted to try it on her doll. She put the key in her doll's mouth and", "first": [[130, 264, 573, 678, 747, 1569, 1879], [109, 954, 1202, 1221, 1406, 1496, 1549, 1829], [339, 371, 503, 994, 1266, 1657, 1939, 2006], [334, 538, 647, 654, 708, 872, 941, 1788], [41, 59, 416, 447, 794, 1845, 1957, 2043]]}];
let chosen=0,worker,busy=false,historyRows=[],loaded=false;
function showMap(token,trace){
  const n=trace.flat().length;
  draw('map',trace,2048);
  text('focus','Input “'+token.replaceAll('\n','↵')+'”');
  text('nactive',fmt(n));text('skip',((1-n/10240)*100).toFixed(2)+'%');
}
function showExample(){
  const row=examples[chosen];
  $('prompt').value=row.prompt;
  text('lead',row.prompt);text('tail',row.text);text('mode','Example');
  text('output-label','Recorded example');text('step','First prediction');
  text('checked','Recorded trace');text('stream-count','');
  showMap(row.token,row.first);$('scrub').disabled=true;
}
$('example').onclick=()=>{chosen=(chosen+1)%examples.length;showExample()};
$('copy').onclick=async()=>{
  try{await navigator.clipboard.writeText($('story').textContent);text('copy','Copied');}
  catch{text('copy','Select text to copy');}
  setTimeout(()=>text('copy','Copy'),1800);
};
function inspect(index){
  const row=historyRows[index];if(!row)return;
  showMap(row.token,row.trace);
  text('step','Step '+(index+1)+' / '+historyRows.length);
  text('stream-count',row.output.length+' tokens');
  text('checked',row.verify?(index+1)*5+' checks passed':'Check off');
}
$('scrub').oninput=e=>inspect(Number(e.target.value));
function finish(message,mode,discard=false){
  if(discard){worker?.terminate();worker=null;loaded=false;}
  busy=false;
  for(const id of ['example','count','verify','prompt'])$(id).disabled=false;
  $('scrub').disabled=historyRows.length<2;
  text('run',loaded?'Run again →':'Load & run locally →');
  text('mode',mode);text('state',message);
  document.querySelector('.progress').hidden=true;
}
$('run').onclick=()=>{
  if(busy){finish('Stopped. The worker and model were released.','Stopped',true);return;}
  const prompt=$('prompt').value, count=Number($('count').value),verify=$('verify').checked;
  if(!prompt.trim()){text('state','Enter a prompt first.');return;}
  if(!window.isSecureContext){text('state','Use HTTPS or localhost to verify the download.');return;}
  const loadStart=performance.now(), alreadyLoaded=loaded;
  const stamps=[];
  for(const id of ['ttft','download','rate','gap'])text(id,'—');
  text('measure-note',verify?'Timing includes an extra dense check at every layer.':'Dense checking is off. Timings exclude file download and verification.');
  busy=true;historyRows=[];
  for(const id of ['example','count','verify','prompt','scrub'])$(id).disabled=true;
  text('run','Stop & release memory');text('output-label','Local output');
  text('state',loaded?'Reading prompt…':'Fetching the tokenizer…');text('mode',loaded?'Running':'Loading');
  text('lead',prompt);text('tail','');text('checked','');text('step','Preparing…');text('stream-count','');
  text('nactive','–');text('skip','–');text('focus','');draw('map',[[],[],[],[],[]],2048);
  const bar=document.querySelector('.progress');bar.hidden=loaded;bar.firstElementChild.style.width='0%';
  try{worker??=new Worker('./model.js');}catch{finish('Open this demo from the hosted site or localhost.','Error',true);return;}
  worker.onerror=()=>finish('The worker stopped. Check your memory and browser settings.','Error',true);
  worker.onmessage=({data:d})=>{
    if(d.type==='load'){
      bar.firstElementChild.style.width=d.bytes/129239920*100+'%';
      text('state','Model download · '+(d.bytes/1e6).toFixed(1)+' / 129.2 MB');
    }else if(d.type==='ready'){
      text('download',alreadyLoaded?'In memory':((performance.now()-loadStart)/1000).toFixed(2)+' s');
      loaded=true;bar.hidden=true;text('mode','Running');text('state','Files verified. Computing on your CPU…');
    }else if(d.type==='step'){
      if(d.output.length>stamps.length){
        stamps.push(d.ms);
        text('ttft',Math.round(stamps[0])+' ms');
        if(stamps.length>1 && d.ms>stamps[0]){
          text('rate',((stamps.length-1)*1000/(d.ms-stamps[0])).toFixed(1)+' tok/s');
          const gaps=stamps.slice(1).map((v,i)=>v-stamps[i]).sort((a,b)=>a-b);
          text('gap',Math.round(gaps[Math.ceil(.95*gaps.length)-1])+' ms');
        }
      }
      historyRows.push({...d,verify});text('tail',d.text);
      $('scrub').max=historyRows.length-1;$('scrub').value=historyRows.length-1;
      inspect(historyRows.length-1);
    }else if(d.type==='done'){
      const last=historyRows.at(-1);
      finish(last.output.length+' tokens in '+(last.ms/1000).toFixed(2)+' s including prefill. Drag the slider to replay.','Complete');
    }else if(d.type==='error'){finish(d.message,'Error',!loaded);}
  };
  worker.postMessage({prompt,count,verify});
};
showExample();
const prompts={compiler:'A compiler reads the same file twice. Why?\nThe answer is',python:'def fibonacci(n):\n    if n < 2:\n        return n\n    return',math:'Calculate 3 * (29 + 17) step by step.\n',spanish:'¿Cómo se forma un arcoíris?',story:'The train stopped at a station nobody had seen before.'};
let suite;
function chart(){
  if(!suite)return;
  const key=$('case').value, rows=suite.rows.filter(r=>r.prompt===key);
  const sum=fn=>rows.reduce((n,r)=>n+fn(r),0);
  const up=$('both').checked?136:0;
  const original=136+up, pages=sum(r=>r.methods.paged_c.bytes)/1048576+up;
  text('sample',prompts[key]);text('before',original+' MiB');text('after',pages.toFixed(2)+' MiB');
  text('active-e',fmt(sum(r=>r.active.length)));text('saving',((1-pages/original)*100).toFixed(1)+'%');
  text('trade','The down projection needed '+fmt(sum(r=>r.methods.paged_c.requests))+' small reads instead of 16. The up projection still needs all 136 MiB.');
  $('reduction').style.width=(pages/original*100)+'%';
  draw('heat',rows.map(r=>r.active),4096);
}
async function page(){
  const ergo=location.hash==='#ergo',speed=location.hash==='#speed';
  const models=location.hash==='#models',direct=location.hash==='#direct';
  const memory=location.hash==='#memory',lookup=location.hash==='#lookup';
  const scale=location.hash==='#scale';
  $('scale').hidden=!scale;
  if(scale&&!$('scale-models').childElementCount&&!$('scale').hasAttribute('aria-busy')){
    $('scale').setAttribute('aria-busy','true');
    renderScale().finally(()=>$('scale').removeAttribute('aria-busy'));
  }
  const adaptive=location.hash==='#adaptive';
  $('adaptive').hidden=!adaptive;
  if(adaptive&&!$('ad-bars').childElementCount&&!$('adaptive').hasAttribute('aria-busy')){
    $('adaptive').setAttribute('aria-busy','true');
    renderAdaptive().finally(()=>$('adaptive').removeAttribute('aria-busy'));
  }
  const readers=location.hash==='#readers';
  $('readers').hidden=!readers;
  if(readers&&!$('reader-models').childElementCount&&!$('readers').hasAttribute('aria-busy')){
    $('readers').setAttribute('aria-busy','true');
    renderReaders().finally(()=>$('readers').removeAttribute('aria-busy'));
  }
  $('lookup').hidden=!lookup;
  if(lookup&&!$('lookup-models').childElementCount&&!$('lookup').hasAttribute('aria-busy')){
    $('lookup').setAttribute('aria-busy','true');
    renderLookup().finally(()=>$('lookup').removeAttribute('aria-busy'));
  }
  $('memory').hidden=!memory;
  if(memory&&!$('memory-models').childElementCount&&!$('memory').hasAttribute('aria-busy')){
    $('memory').setAttribute('aria-busy','true');
    renderMemory().finally(()=>$('memory').removeAttribute('aria-busy'));
  }
  $('direct').hidden=!direct;
  if(direct&&!$('direct-chart').childElementCount&&!$('direct').hasAttribute('aria-busy')){
    $('direct').setAttribute('aria-busy','true');
    renderDirect().finally(()=>$('direct').removeAttribute('aria-busy'));
  }
  $('models').hidden=!models;
  if(models){
    $('nav-models').setAttribute('aria-current','page');
    if(!$('choices').childElementCount)renderModels();
  }else $('nav-models').removeAttribute('aria-current');
  $('perf').hidden=!speed;
  if(speed){
    $('nav-speed').setAttribute('aria-current','page');
    if(!$('first-plot').childElementCount)renderSpeed();
    if(!$('fast-models').childElementCount)renderReplay();
  }else $('nav-speed').removeAttribute('aria-current');
  for(const id of ['live','ergo']){
    $(id).hidden=scale||adaptive||readers||lookup||memory||direct||models||speed||(id==='ergo')!==ergo;
    if($(id).hidden)$('nav-'+id).removeAttribute('aria-current');
    else $('nav-'+id).setAttribute('aria-current','page');
  }
  if(memory||lookup||readers||adaptive||scale)$('nav-speed').setAttribute('aria-current','page');
  if(direct)$('nav-ergo').setAttribute('aria-current','page');
  window.scrollTo(0,0);
  if(ergo&&!suite){
    try{
      const response=await fetch('./suite.json');suite=await response.json();
      $('case').replaceChildren();
      for(const k of Object.keys(prompts))$('case').add(new Option(k[0].toUpperCase()+k.slice(1),k));
      chart();
    }catch{text('sample','Load failed. Refresh to retry.');}
  }
}
$('case').onchange=chart;$('both').onchange=chart;
window.addEventListener('hashchange',page);page();
window.addEventListener('load',()=>window.scrollTo(0,0),{once:true});

async function renderSpeed(){
  try{
    const result=await (await fetch('./response.json')).json();
    const a=result.medians.serial,b=result.medians.dispatch;
    function plot(id,field,suffix){
      const root=$(id);
      for(const [label,num] of [['Serial',a[field]],['Parallel',b[field]]]){
        const row=document.createElement('div');row.className='line';
        const name=document.createElement('b');name.textContent=label;
        const number=document.createElement('span');number.textContent=num.toFixed(field==='first_ms'?0:1)+suffix;
        row.append(name,number);
        const track=document.createElement('div');track.className='track';
        const fill=document.createElement('div');fill.style.width=100*num/Math.max(a[field],b[field])+'%';
        if(label==='Parallel')fill.style.background='var(--green)';
        track.append(fill);root.append(row,track);
      }
    }
    plot('first-plot','first_ms',' ms');plot('rate-plot','decode_tps',' tok/s');
    const max=Math.max(...result.trials.map(r=>r.total_ms));
    let same=0;
    for(const r of result.trials.filter(t=>t.mode==='serial')){
      const t=result.trials.find(t=>t.mode==='dispatch'&&t.round===r.round&&t.prompt===r.prompt);
      if(JSON.stringify(r.ids)===JSON.stringify(t.ids))same++;
      const row=document.createElement('div');row.className='trial';
      const label=document.createElement('span');label.textContent=['Code','Sky','Story'][r.prompt]+' '+(r.round+1);
      const bars=document.createElement('div');
      for(const m of [r,t]){
        const bar=document.createElement('div');
        bar.style.width=m.total_ms/max*100+'%';bars.append(bar);
      }
      const times=document.createElement('span');times.textContent=[r,t].map(m=>(m.total_ms/1000).toFixed(2)).join(' / ');
      row.append(label,bars,times);$('trial-bars').append(row);
    }
    text('parity',same+'/9 identical');
    text('s-total',(a.total_ms/1000).toFixed(2)+' s');text('p-total',(b.total_ms/1000).toFixed(2)+' s');
    text('s-gap',Math.round(a.p95_gap_ms)+' ms');text('p-gap',Math.round(b.p95_gap_ms)+' ms');
    text('load-time',result.load_seconds.toFixed(1)+' s');text('rss',Math.round(result.peak_rss_bytes/1048576)+' MiB');
  }catch{text('first-plot','Could not load the results. Please reload.');}
}

async function renderModels(){
  const names={smol:'SmolLM2 135M',qwen25:'Qwen2.5 0.5B',coder:'Qwen2.5 Coder',qwen3:'Qwen3 0.6B',deepseek:'DeepSeek R1 Distill'};
  const seconds=ms=>(ms/1000).toFixed(2)+' s';
  function choose(m){
    for(const b of $('choices').children)b.setAttribute('aria-pressed',String(b.value===m.key));
    text('selected',m.model);
    $('checkpoint').href='https://huggingface.co/mlx-community/'+m.model+'/tree/'+m.revision;
    text('document',m.document);
    const sample=m.trials[0].shared;
    let correct=0,matched=0;
    $('answers').replaceChildren();
    sample.responses.forEach((r,i)=>{
      const row=document.createElement('div'),answer=document.createElement('b');
      row.textContent=m.questions[i];
      const exact=r.text.trim().toLowerCase()===m.expected[i].toLowerCase();
      if(exact)correct++;
      answer.textContent=(exact?'✓ ':'')+(r.text||'(empty)');
      row.append(answer);$('answers').append(row);
    });
    text('correct',correct+'/3 exact');
    const max=Math.max(...m.trials.flatMap(t=>[t.independent.elapsed_ms,t.shared.elapsed_ms]));
    let base=0,shared=0;
    $('comparisons').replaceChildren();
    m.trials.forEach((t,i)=>{
      base+=t.independent.elapsed_ms;shared+=t.shared.elapsed_ms;
      t.shared.responses.forEach((r,j)=>{
        if(JSON.stringify(r.generated)===JSON.stringify(t.independent.responses[j].generated))matched++;
      });
      for(const key of ['independent','shared']){
        const ms=t[key].elapsed_ms;
        const row=document.createElement('div');row.className='line';
        const name=document.createElement('span'),time=document.createElement('span');
        name.textContent='Run '+(i+1)+' · '+(key==='shared'?'Shared':'Independent');
        time.textContent=seconds(ms);row.append(name,time);
        const bar=document.createElement('div'),fill=document.createElement('div');
        bar.className='track '+key;fill.style.width=100*ms/max+'%';bar.append(fill);
        $('comparisons').append(row,bar);
      }
    });
    text('ratio',(base/shared).toFixed(2)+'×');
    text('omitted',sample.reused+'/'+sample.prompt_tokens);
    text('matching',matched+'/6 replies identical');
    const n=m.reference.results.reduce((s,r)=>s+r.tokens.length,0);
    text('refcheck',n+' IDs checked vs Transformers');
    text('file-size',Math.round(Object.values(m.checkpoint).reduce((s,f)=>s+f[0],0)/1e6)+' MB');
    text('peak',Math.round(m.peak_rss_bytes/1048576)+' MiB');
    text('allocation',(sample.kv_bytes/1048576).toFixed(1)+' MiB');
    text('batch-time',seconds(shared/m.trials.length));
    text('command','pagemoe ask '+m.key+' --cache .cache --document note.txt --verify --tokens 8 '+m.questions.map(q=>'"'+q+'"').join(' '));
  }
  try{
    const reports=await (await fetch('./models.json')).json();
    for(const m of reports){
      const b=document.createElement('button');
      b.textContent=names[m.key];b.value=m.key;b.onclick=()=>choose(m);
      $('choices').append(b);
    }
    choose(reports.find(m=>m.key==='qwen3'));
  }catch{text('choices','Could not load the measurements. Please reload.');}
}

async function renderReplay(){
  const names={smol:'SmolLM2 135M',qwen25:'Qwen2.5 0.5B',coder:'Qwen2.5 Coder',qwen3:'Qwen3 0.6B',deepseek:'DeepSeek R1 Distill'};
  const secs=ms=>(ms/1000).toFixed(2)+' s';
  const slider=$('playhead'), play=$('play-pair'), select=$('pair');
  let data,report,pair,end,frame=null,elapsed=0;
  function pause(){
    if(frame!==null)cancelAnimationFrame(frame);
    frame=null;
    play.textContent=elapsed===0||elapsed>=end?'Replay':'Resume';
  }
  function seek(ms){
    elapsed=Math.min(ms,end);
    slider.value=Math.round(elapsed);
    text('clock',secs(elapsed));
    for(const [i,row] of pair.entries()){
      const id=i?'fast':'slow';
      const shown=row.token_ms.filter(t=>t<=elapsed).length;
      text(id+'-text',shown?report.replay[row.prompt][shown-1]:'Reading prompt…');
      text(id+'-time',shown+' / '+row.ids.length+' · '+secs(row.first_ms)+' to first token');
    }
  }
  function choosePair(){
    const [prompt,round]=select.value.split('-').map(Number);
    pair=report.trials.filter(r=>r.round===round&&r.prompt===prompt).sort((a,b)=>a.tile-b.tile);
    end=Math.ceil(Math.max(...pair.map(r=>r.total_ms)));
    slider.max=end;
    text('race-prompt',data.prompts[prompt]);
    text('race-note',pair[0].prompt_tokens+' input tokens · '+pair[0].ids.length+' generated · Recorded CPU timings');
    seek(end);
    pause();
  }
  function choose(key){
    report=data.reports[key];
    for(const b of $('fast-models').children)b.setAttribute('aria-pressed',String(b.value===key));
    const a=report.medians.original,b=report.medians.tiled;
    text('factor',(a.first_ms/b.first_ms).toFixed(2)+'×');
    text('new-first',Math.round(b.first_ms)+' ms');
    text('fast-rate',a.decode_tps.toFixed(1)+' → '+b.decode_tps.toFixed(1)+' tok/s');
    text('fast-total',secs(a.total_ms)+' → '+secs(b.total_ms));
    text('fast-command','pagemoe ask '+key+' --cache .cache --tokens 2 "Hello"\npython -m pagemoe.prefill '+key+' --resume .cache/timing');
    const bars=$('fast-bars');
    bars.replaceChildren();
    for(const [label,row] of [['Original',a],['Eight at a time',b]]){
      const line=document.createElement('div'),name=document.createElement('b'),number=document.createElement('b');
      line.className='line';name.textContent=label;number.textContent=Math.round(row.first_ms)+' ms';
      const bar=document.createElement('div'),fill=document.createElement('div');
      bar.className='track';fill.style.width=100*row.first_ms/Math.max(a.first_ms,b.first_ms)+'%';
      line.append(name,number);bar.append(fill);bars.append(line,bar);
    }
    choosePair();
  }
  try{
    data=await (await fetch('./prefill.json')).json();
    for(let round=0;round<data.rounds;round++){
      ['Code','Story'].forEach((label,i)=>select.add(new Option(label+' · Run '+(round+1),i+'-'+round)));
    }
    select.value='1-0';
    for(const key of Object.keys(names)){
      const button=document.createElement('button');
      button.textContent=names[key];button.value=key;button.onclick=()=>choose(key);
      $('fast-models').append(button);
    }
    choose('qwen3');
    select.onchange=choosePair;
    slider.oninput=()=>{seek(Number(slider.value));pause()};
    play.disabled=false;
    play.onclick=()=>{
      if(frame!==null)return pause();
      if(elapsed>=end)seek(0);
      play.textContent='Pause';
      const start=performance.now()-elapsed;
      function tick(now){
        seek(Math.max(0,now-start));
        if(elapsed>=end)return pause();
        frame=requestAnimationFrame(tick);
      }
      frame=requestAnimationFrame(tick);
    };
    window.addEventListener('hashchange',pause);
  }catch{text('fast-models','Could not load the recorded responses. Please reload.');}
}

async function renderDirect(){
  const labels={
    native:'Original C · buffered',
    mapped_dense:'Reopen · dense',
    direct:'Reopen · skip zeros',
    paged:'Converted pages · warm',
    reuse_dense:'Retained · dense',
    reuse:'Retained · skip zeros'
  };
  const median=values=>{
    const a=values.slice().sort((x,y)=>x-y),i=Math.floor(a.length/2);
    return a.length%2?a[i]:(a[i-1]+a[i])/2;
  };
  const time=(r,k)=>median(r.ms[k].map(([a,b])=>a+b));
  const chart=$('direct-chart'),grid=$('expert-choices');
  try{
    const result=await (await fetch('./direct.json')).json();
    grid.replaceChildren();
    const buttons=new Map();
    function choose(selected){
      const rows=selected?[selected]:result.rows;
      const durations=Object.keys(labels).map(k=>median(rows.map(r=>time(r,k))));
      const max=Math.max(...durations);
      const [original,,,,dense,sparse]=durations;
      text('direct-focus',selected?'Expert '+selected.expert:'All '+rows.length+' calls');
      text('direct-factor',(original/sparse).toFixed(2)+'×');
      text('direct-time',sparse.toFixed(2)+' ms');
      chart.replaceChildren();
      Object.keys(labels).forEach((key,i)=>{
        const row=document.createElement('div');row.className='line';
        const name=document.createElement('b'),value=document.createElement('b');
        name.textContent=labels[key];value.textContent=durations[i].toFixed(2)+' ms';
        row.append(name,value);
        const track=document.createElement('div'),bar=document.createElement('div');
        track.className='track '+key;
        bar.style.width=100*durations[i]/max+'%';track.append(bar);chart.append(row,track);
      });
      for(const [r,b] of buttons)b.setAttribute('aria-pressed',String(r===selected));
      const wins=rows.filter(r=>time(r,'reuse')<time(r,'reuse_dense')).length;
      const context=selected?selected.prompt+' · '+selected.active+' active channels. ':
        'Skipping zeros won '+wins+' of '+rows.length+' comparisons. ';
      text('direct-compare',context+'With both mappings retained, skipping zeros took '+
        (100*Math.abs(1-sparse/dense)).toFixed(1)+'% '+(sparse<dense?'less':'more')+' time than dense math.');
    }
    for(const key of Object.keys(prompts)){
      const group=document.createElement('div');
      const label=document.createElement('span');label.textContent=key;group.append(label);
      for(const r of result.rows.filter(r=>r.prompt===key)){
        const b=document.createElement('button');
        b.textContent=r.expert;
        b.setAttribute('aria-label',key+' expert '+r.expert);
        b.onclick=()=>choose(r);buttons.set(r,b);group.append(b);
      }
      grid.append(group);
    }
    $('all-calls').onclick=()=>choose(null);
    choose(null);
  }catch{text('direct-chart','Could not load the measurements. Please reload.');}
  try{
    const replay=await (await fetch('./stream.json')).json();
    const panel=$('budgets');
    const base=replay.median_pass_ms.native;
    panel.replaceChildren();
    text('pass-base',base.toFixed(1)+' ms');
    function budget(key){
      const rows=replay.rows.filter(r=>r.round>0&&r.mode===key);
      const times=rows.map(r=>r.ms.reduce((a,b)=>a+b,0));
      const ms=median(times),{hits,misses}=rows[0];
      text('pass-ms',ms.toFixed(1)+' ms');
      text('pass-hits',hits+' / '+(hits+misses));
      text('pass-ratio',(base/ms).toFixed(2)+'×');
      text('pass-range','Six warm passes in ms · '+times.map(t=>t.toFixed(1)).join(' · '));
      for(const b of panel.children)b.setAttribute('aria-pressed',String(b.dataset.key===key));
    }
    for(const key of ['direct','one','eight','all']){
      const b=document.createElement('button');
      b.dataset.key=key;
      b.textContent=replay.budgets_mib[key].toLocaleString('en-US')+' MiB';
      b.onclick=()=>budget(key);panel.append(b);
    }
    budget('direct');
  }catch{text('budgets','Could not load the replay. Please reload.');}
}

async function renderMemory(){
  const names={smol:'SmolLM2 135M',qwen25:'Qwen2.5 0.5B',coder:'Qwen2.5 Coder',qwen3:'Qwen3 0.6B',deepseek:'DeepSeek R1 Distill 1.5B'};
  const panel=$('memory-models'), select=$('memory-trial');
  const mib=n=>(n/1048576).toFixed(1)+' MiB';
  const secs=ms=>(ms/1000).toFixed(2)+' s';
  const item=(tag,label)=>{
    const el=document.createElement(tag);el.textContent=label;return el;
  };
  try{
    const data=await (await fetch('./memory.json')).json();
    const lanes=await (await fetch('./lanes.json')).json();
    function choose(key){
      for(const b of panel.children)b.setAttribute('aria-pressed',String(b.value===key));
      const report=data.reports[key],a=report.mapped,b=report.streamed;
      text('memory-key',names[key]);
      text('memory-less',(100*(1-b.peak_rss_bytes/a.peak_rss_bytes)).toFixed(1)+'%');
      text('memory-saved',mib(a.peak_rss_bytes-b.peak_rss_bytes));
      const plot=$('memory-plot'), metrics=$('memory-metrics');
      plot.replaceChildren();
      for(const [name,r] of [['Whole file',a],['8 MiB window',b]]){
        const row=document.createElement('div');row.className='line';
        row.append(item('span',name),item('b',mib(r.peak_rss_bytes)));
        const track=document.createElement('div'),fill=document.createElement('div');
        track.className='track';fill.style.width=100*r.peak_rss_bytes/Math.max(a.peak_rss_bytes,b.peak_rss_bytes)+'%';
        track.append(fill);plot.append(row,track);
      }
      metrics.replaceChildren(...['Median','Mapped','Window'].map(x=>item('span',x)));
      for(const [name,field,fn] of [['Load','load_ms',secs],['First token','first_ms',secs],
          ['Tokens/s','decode_tps',t=>t.toFixed(1)],['Generation','total_ms',secs]]){
        metrics.append(item('span',name),item('span',fn(a[field])),item('span',fn(b[field])));
      }
      text('memory-equal',report.paired_ids+' / '+report.paired_ids+' generated token IDs matched across both rounds.');
      const pairs=lanes.reports[key].trials, lanePlot=$('lane-summary');
      const avg=(n,k)=>(pairs[0][n][k]+pairs[1][n][k])/2;
      const savings=100*(1-avg(4,'payload_bytes')/avg(1,'payload_bytes'));
      lanePlot.replaceChildren();
      for(const [label,value] of [['Sequential',secs(avg(1,'ms'))],['Four lanes',secs(avg(4,'ms'))],
        ['Fewer bytes read',savings.toFixed(1)+'%'],['Extra KV memory',mib(avg(4,'kv_bytes')-avg(1,'kv_bytes'))]]){
        const d=document.createElement('div');d.append(item('small',label),item('strong',value));lanePlot.append(d);
      }
      text('lane-note',pairs.map((pair,i)=>'Round '+(i+1)+' · '+secs(pair[1].ms)+' → '+secs(pair[4].ms)).join('   /   '));
      text('memory-command','pagemoe chat '+key+' --cache .cache --window-mib 8 --stats');
      select.replaceChildren();
      for(let r=0;r<data.rounds;r++){
        for(const label of ['Parcel','Python'])select.add(new Option(label+' · Round '+(r+1)));
      }
      function inspect(){
        const prompt=select.selectedIndex%2, start=2*Math.floor(select.selectedIndex/2);
        const [base,candidate]=report.runs.slice(start,start+2).sort((x,y)=>x.window_mib-y.window_mib);
        const [u,v]=[base,candidate].map(x=>x.trials.find(t=>t.prompt===prompt));
        text('memory-prompt',data.prompts[prompt]);
        const trace=$('memory-trace');trace.replaceChildren();
        for(const [label,value] of [['Mapped peak',mib(base.peak_rss_bytes)],['Window peak',mib(candidate.peak_rss_bytes)],
          ['Mapped time',secs(u.total_ms)],['Window time',secs(v.total_ms)]]){
          const d=document.createElement('div');d.append(item('small',label),item('strong',value));trace.append(d);
        }
        const identical=JSON.stringify(u.ids)===JSON.stringify(v.ids)&&u.stop===v.stop;
        text('memory-stop',(identical?u.ids.length+' matching tokens':'Different outputs')+
          (u.stop==='eos'?' · Model reached its stop token.':' · Stopped at the output limit.')+
          ' Peaks cover both prompts in each process.');
        text('memory-traffic','Across both prompts the window requested '+
          (candidate.window.payload_bytes/1e9).toFixed(2)+' GB in '+
          candidate.window.read_calls.toLocaleString('en-US')+' reads. The OS can serve repeated reads from its cache. Physical disk traffic was not measured.');
      }
      select.onchange=inspect;inspect();
    }
    for(const key of Object.keys(data.reports)){
      const button=item('button',names[key]);button.value=key;button.onclick=()=>choose(key);panel.append(button);
    }
    choose('deepseek');
  }catch{text('memory-models','Could not load the memory study. Please reload.');}
}

async function renderLookup(){
  const names={smol:'SmolLM2 135M',qwen25:'Qwen2.5 0.5B',coder:'Qwen2.5 Coder',qwen3:'Qwen3 0.6B',deepseek:'DeepSeek R1 Distill 1.5B'};
  const buttons=$('lookup-models'), select=$('lookup-pair'), slider=$('lookup-scan');
  const next=$('lookup-next'), tokens=$('lookup-tokens');
  const seconds=v=>(v/1000).toFixed(2)+' s';
  try{
    const data=await (await fetch('./lookup.json')).json();
    let report;
    function show(){
      const pair=report.trials[select.selectedIndex], a=pair.greedy, b=pair.lookup;
      const stats=b.stats, n=b.ids.length, base=n-1+Number(n<data.limit);
      const accepted=new Set();
      for(const s of stats.spans)for(let i=0;i<s.accepted;i++)accepted.add(s.at+i);
      const steps=[{shown:1,event:'The first token comes from reading the prompt.'}];
      for(let cursor=1;steps.length<=stats.passes;){
        const span=stats.spans.find(s=>s.at===cursor);
        const k=span?span.accepted:0;
        cursor+=k+1;
        const suffix=cursor>n?'Stop token.':span&&k<span.drafted?'The next guess was corrected.':'One model prediction.';
        const event=(span?'Accepted '+k+' of '+span.drafted+' guesses. ':'')+suffix;
        steps.push({shown:Math.min(n,cursor),event});
      }
      tokens.replaceChildren();
      for(let i=0;i<n;i++){
        const el=document.createElement('i');
        if(accepted.has(i))el.className='accepted';
        tokens.append(el);
      }
      function seek(i){
        slider.value=i;
        text('lookup-position','Pass '+i+' / '+stats.passes);
        text('lookup-output',pair.prefixes[steps[i].shown-1]);
        text('lookup-event',steps[i].event);
        next.disabled=i>=stats.passes;
        Array.from(tokens.children).forEach((el,j)=>el.classList.toggle('future',j>=steps[i].shown));
      }
      slider.max=stats.passes;
      slider.oninput=()=>seek(Number(slider.value));
      $('lookup-start').onclick=()=>seek(0);
      next.onclick=()=>seek(Math.min(stats.passes,Number(slider.value)+1));
      seek(stats.passes);
      text('lookup-prompt',data.prompts[pair.task]);
      text('lookup-accepted',stats.accepted+' / '+n);
      text('lookup-passes',base+' → '+stats.passes);
      const grid=$('lookup-metrics');
      grid.replaceChildren();
      function row(...items){
        for(const s of items){
          const el=document.createElement('span');el.textContent=s;grid.append(el);
        }
      }
      row('','Standard','Lookup');
      for(const [label,key,fmt] of [['First token','first_ms',seconds],['Total time','total_ms',seconds],
          ['Tokens/s','decode_tps',v=>v==null?'—':v.toFixed(1)],['Weights','payload_bytes',v=>(v/1e9).toFixed(2)+' GB']]){
        row(label,fmt(a[key]),fmt(b[key]));
      }
      const equal=JSON.stringify(a.ids)===JSON.stringify(b.ids);
      text('lookup-match',(equal?n+' matching token IDs. ':'Output mismatch. ')+
        (n===data.limit?'Output limit reached. ':'Model stopped. ')+stats.drafted+' guesses checked.');
    }
    function choose(key){
      report=data.reports[key];
      for(const button of buttons.children)button.setAttribute('aria-pressed',String(button.value===key));
      const previous=select.selectedIndex;
      select.replaceChildren();
      for(const t of report.trials)select.add(new Option((t.task==='story'?'Story':'Address')+' · Round '+(t.round+1)));
      select.selectedIndex=Math.max(0,previous);
      text('lookup-command','pagemoe chat '+key+' --cache .cache --window-mib 8 --lookup --stats\n# Enter /quit, then run\npython -m research.lookup '+key);
      show();
    }
    select.onchange=show;
    for(const key of Object.keys(data.reports)){
      const b=document.createElement('button');
      b.textContent=names[key];b.value=key;b.onclick=()=>choose(key);buttons.append(b);
    }
    choose('qwen3');
  }catch{text('lookup-models','Could not load the lookup study. Please reload.');}
  try{
    const check=await (await fetch('./lookup-tasks.json')).json();
    const tasks=$('check-task'), times=$('check-times');
    tasks.replaceChildren();
    for(const r of check.rows)tasks.add(new Option(r.task[0].toUpperCase()+r.task.slice(1)));
    function compare(){
      const r=check.rows[tasks.selectedIndex];
      text('check-prompt',r.prompt);
      text('expected-text',r.expected);
      text('actual-text',r.output||'Empty response');
      times.replaceChildren();
      for(const [name,value] of [['Exact answer',r.exact?'Yes':'No'],['Mapped',seconds(r.modes.mapped.total_ms)],
        ['8 MiB',seconds(r.modes.window.total_ms)],['8 MiB + lookup',seconds(r.modes.lookup.total_ms)]]){
        const d=document.createElement('div'),label=document.createElement('small'),v=document.createElement('strong');
        label.textContent=name;v.textContent=value;d.append(label,v);times.append(d);
      }
      text('check-summary',r.modes.lookup.ids.length+' matching tokens · '+(r.stop==='eos'?'Model stopped':'Output limit reached')+
        ' · '+check.rows.filter(t=>t.exact).length+' of '+check.rows.length+' exact answers after trimming outer spaces.');
    }
    tasks.onchange=compare;compare();
  }catch{text('check-prompt','Could not load the answer check. Please reload.');}
}

async function renderReaders(){
  const names={smol:'SmolLM2 135M',qwen25:'Qwen2.5 0.5B',coder:'Qwen2.5 Coder',qwen3:'Qwen3 0.6B',deepseek:'DeepSeek R1 Distill 1.5B','qwen3-4b':'Qwen3 4B'};
  const seconds=ms=>(ms/1000).toFixed(2)+' s';
  const rate=v=>v==null?'—':v.toFixed(1);
  const buttons=$('reader-models'), select=$('reader-pair'), slide=$('reader-slider'), play=$('reader-play');
  const make=(name,label='')=>{const el=document.createElement(name);el.textContent=label;return el};
  let report, end=0, now=0, frame=null, tracks=[];
  function seek(ms){
    now=Math.min(end,Math.max(0,ms));slide.value=Math.round(now);text('reader-clock',seconds(now));
    for(const {run,label,bar,ticks} of tracks){
      label.textContent=run.token_ms.filter(t=>t<=now).length+' tokens · '+seconds(run.total_ms);
      bar.style.width=100*Math.min(now,run.total_ms)/end+'%';
      ticks.forEach((tick,i)=>{tick.hidden=run.token_ms[i]>now});
    }
  }
  function pause(){
    if(frame!==null)cancelAnimationFrame(frame);
    frame=null;play.textContent=now>0&&now<end?'Resume':'Replay';
  }
  try{
    const data=await (await fetch('./readers.json')).json();
    function show(){
      pause();
      const index=select.selectedIndex, offset=2*Math.floor(index/2), id=index%2;
      const [base,fast]=report.processes.slice(offset,offset+2).sort((x,y)=>x.readers-y.readers);
      const [a,b]=[base,fast].map(p=>p.runs.find(r=>r.prompt===id));
      text('reader-prompt',data.prompts[id]);
      text('reader-ratio',(a.total_ms/b.total_ms).toFixed(2)+'×');
      text('reader-rate',rate(b.decode_tps));
      text('reader-output',b.output);
      const same=JSON.stringify(a.ids)===JSON.stringify(b.ids)&&a.stop===b.stop;
      text('reader-check',same?b.ids.length+' identical token IDs':'Output mismatch');
      text('reader-stop',(b.stop==='limit'?'Output limit reached':'Model stopped')+' · '+b.input_ids.length+' prompt tokens · '+b.ids.length+' generated');
      text('reader-note',(a.payload_bytes===b.payload_bytes?'Same requested bytes. ':'Different byte counts. ')+
        (b.reads/a.reads).toFixed(1)+'× as many read calls with eight readers.');
      const grid=$('reader-metrics');grid.replaceChildren();
      function row(...cells){for(const c of cells)grid.append(make('span',c))}
      row('','Standard','8 readers');
      row('First token',seconds(a.first_ms),seconds(b.first_ms));
      row('Tokens/s',rate(a.decode_tps),rate(b.decode_tps));
      row('Total time',seconds(a.total_ms),seconds(b.total_ms));
      row('Peak RSS',...([base,fast].map(p=>(p.peak_rss_bytes/1048576).toFixed(1)+' MiB')));
      row('Weights',...([a,b].map(r=>(r.payload_bytes/1e9).toFixed(2)+' GB')));
      row('Read calls',a.reads.toLocaleString('en-US'),b.reads.toLocaleString('en-US'));
      const lines=$('reader-lines');lines.replaceChildren();
      end=Math.ceil(Math.max(a.total_ms,b.total_ms));slide.max=end;
      tracks=[a,b].map((run,i)=>{
        const heading=make('div'), label=make('b'),track=make('div'),bar=make('div');
        heading.className='line';heading.append(make('span',i?'8 readers':'Standard'),label);
        track.className='track';track.append(bar);
        const ticks=run.token_ms.map(t=>{
          const tick=make('i');tick.style.left=100*t/end+'%';track.append(tick);return tick;
        });
        lines.append(heading,track);
        return {run,label,bar,ticks};
      });
      seek(end);pause();
    }
    function choose(key){
      report=data.reports[key];
      for(const button of buttons.children)button.setAttribute('aria-pressed',String(button.value===key));
      text('reader-title',names[key]);
      const {standard:a,parallel:b,processes:ps}=report;
      const wins=[[0,1],[3,2]].reduce((sum,[i,j])=>sum+ps[i].runs.filter((r,k)=>r.total_ms>ps[j].runs[k].total_ms).length,0);
      const summary=$('reader-summary');
      summary.replaceChildren(make('b','All four comparisons · '+names[key]),
        make('p','Eight readers finished faster in '+wins+' of 4 trials. Total time went from '+
          seconds(a.total_ms)+' to '+seconds(b.total_ms)+'. Median first token went from '+
          seconds(a.first_ms)+' to '+seconds(b.first_ms)+'.'));
      text('reader-command','pagemoe chat '+key+' --cache .cache --window-mib 8 --stats\npagemoe tune '+key+' --cache .cache');
      show();
    }
    play.onclick=()=>{
      if(frame!==null){pause();return}
      if(now>=end)seek(0);
      const start=performance.now()-now;play.textContent='Pause';
      function advance(t){
        seek(t-start);
        if(now>=end)pause();else frame=requestAnimationFrame(advance);
      }
      frame=requestAnimationFrame(advance);
    };
    slide.oninput=()=>{seek(Number(slide.value));pause()};
    select.onchange=show;select.replaceChildren();
    for(const r of [1,2])for(const task of ['Title','Piano'])select.add(new Option(task+' · Round '+r));
    for(const key of Object.keys(data.reports)){
      const b=make('button',names[key]);b.value=key;b.onclick=()=>choose(key);buttons.append(b);
    }
    select.selectedIndex=1;
    window.addEventListener('hashchange',pause);
    choose('qwen3-4b');
  }catch{text('reader-models','Could not load the reader study. Please reload.');}
}

async function renderAdaptive(){
  const labels={standard:'Standard',parallel:'8 readers',adaptive:'Adaptive'};
  const name=mode=>labels[mode.split('+')[0]]+(mode.includes('+')?' + reuse':'');
  const seconds=ms=>(ms/1000).toFixed(2)+' s';
  const make=(tag,s)=>{const el=document.createElement(tag);el.textContent=s;return el};
  const model=$('ad-model'), round=$('ad-round'), task=$('ad-task'), bars=$('ad-bars');
  let selected='adaptive+reuse';
  try{
    const data=await (await fetch('./adaptive.json')).json();
    const order=['standard','parallel','adaptive','standard+reuse','parallel+reuse','adaptive+reuse'];
    function show(){
      const group=data.reports[model.value].processes.slice(round.selectedIndex*6,round.selectedIndex*6+6);
      const process=mode=>group.find(p=>p.mode===mode);
      const row=mode=>process(mode).runs[task.selectedIndex];
      const times=order.map(mode=>row(mode).total_ms);
      const p=process(selected), r=row(selected);
      for(const [i,button] of [...bars.children].entries()){
        button.setAttribute('aria-pressed',String(order[i]===selected));
        button.querySelector('i').style.width=(100*times[i]/Math.max(...times))+'%';
        button.querySelector('b').textContent=seconds(times[i]);
      }
      const matched=group.every(o=>{
        const a=o.runs[task.selectedIndex];
        return JSON.stringify(r.ids)===JSON.stringify(a.ids)&&r.stop===a.stop;
      });
      text('ad-agreement',matched?r.ids.length+' output IDs matched in all six modes':'Output mismatch');
      text('ad-prompt',data.prompts[task.selectedIndex]);
      text('ad-name',name(selected));
      text('ad-first',seconds(r.first_ms));
      text('ad-rate',r.decode_tps===null?'—':r.decode_tps.toFixed(2));
      text('ad-output',r.output);
      const goal=data.expected[task.selectedIndex];
      const scored=r.output.trim().toLowerCase().replace(/[.!]$/,'')===goal;
      text('ad-stop',(r.stop==='limit'?'12-token limit':'Model stopped')+
        (goal?' · '+(scored?'Answer matched':'Expected “'+goal+'”'):' · Writing sample, ungraded'));
      text('ad-count',r.reused+' of '+r.input_ids.length+' prompt positions reused');
      $('ad-strip').replaceChildren(...r.input_ids.map((_,i)=>{
        const tick=make('i','');if(i<r.reused)tick.className='saved';return tick;
      }));
      text('ad-info',(r.payload_bytes/1e9).toFixed(2)+' GB requested · '+(p.peak_rss_bytes/2**20).toFixed(1)+' MiB peak RSS');
      const total=mode=>process(mode).runs.reduce((t,x)=>t+x.total_ms,0);
      text('ad-comparison','Across all three prompts this round, '+name(selected)+' took '+seconds(total(selected))+
        '. The fastest setting was '+name(order.slice().sort((a,b)=>total(a)-total(b))[0])+'.');
      const variant=selected.includes('+')?'adaptive+reuse':'adaptive';
      const table=$('ad-widths');table.replaceChildren();
      const line=(...items)=>table.append(...items.map(i=>make('span',i)));
      line('Width','Standard layers','Parallel layers','Switches','Last choice');
      const widths=process(variant).policy.widths;
      for(const [width,s] of Object.entries(widths)){
        line(width,s.standard_layers,s.parallel_layers,s.switches,s.chosen?s.chosen+' readers':'Standard');
      }
      const checks=Object.values(widths).reduce((n,s)=>n+s.reviews,0);
      text('ad-events',name(variant)+' · '+checks+' completed comparisons. Width is the number of positions processed together.');
      text('ad-cmd','pagemoe chat '+model.value+' --cache .cache --adaptive --reuse-mib 32 --tokens 12 --stats');
      text('ad-questions',data.prompts.slice(1).join('\n'));
    }
    bars.replaceChildren();
    for(const mode of order){
      const button=make('button',''),track=make('span','');
      track.append(make('i',''));
      button.append(make('span',name(mode)),track,make('b',''));
      button.onclick=()=>{selected=mode;show()};
      bars.append(button);
    }
    for(const select of [model,round,task])select.onchange=show;
    show();
  }catch{text('ad-bars','Could not load the adaptive benchmark. Please reload.')}
}
