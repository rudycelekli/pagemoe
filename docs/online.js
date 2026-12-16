'use strict';
const el = id => document.getElementById(id);
const put = (id, value) => { el(id).textContent = value; };
const mb = n => (n / 1e6).toFixed(2);
function bar(where, name, value, total, text, focus=false) {
  const row = document.createElement('div');
  row.className = focus ? 'row focus' : 'row';
  const label = document.createElement('span');
  label.textContent = name;
  const rail = document.createElement('div');
  rail.className = 'rail';
  const fill = document.createElement('i');
  fill.style.width = (100 * value / total) + '%';
  rail.append(fill);
  const right = document.createElement('span');
  right.textContent = text;
  row.append(label, rail, right);
  el(where).append(row);
}
function render(data) {
  const titles = {host:'Ergo features',nativeKimi:'Kimi features',coordinates:'64 coordinates',
    ergo:'Ergo branch',kimi:'Kimi branch',equal:'Equal blend',mixture:'Gated blend',
    scrambled:'Scrambled map',packed:'Int8 blend',learned:'Learned blend',
    selective:'Selective calls',random:'Random calls',local:'Without Kimi'};
  function study() {
    const key = el('panel').value;
    const t = data[key];
    el('accuracy').replaceChildren();
    for (const [arm, correct] of Object.entries(t.correct)) {
      bar('accuracy', titles[arm], correct, t.n, correct+' / '+t.n, arm===t.focus);
    }
    const pair = t.pairs.host;
    put('verdict', titles[t.focus]+' corrected '+pair.wins+' Ergo errors and introduced '+pair.losses+
      '. '+(t.passes?'Met':'Missed')+' the predeclared target.');
    const counts = t.kimi.uses;
    put('used', counts.filter(Boolean).length+' of 4 used');
    put('context',key==='bridge'?'Original offsets. The restricted router picked expert 50 every time.':
      key==='bank'?'Training averages set the new router offsets. Readout weights were 60% host, 30% Ergo branch and 10% Kimi branch.':
      'The host requested help on '+t.calls+' of '+t.n+' examples. The chart excludes bypassed examples.');
    el('routes').replaceChildren();
    t.kimi.experts.forEach((id,i) => bar('routes','Expert '+id,counts[i],t.calls||t.n,counts[i]));
    put('signal','On all '+t.n+' inputs, mean cosine with actual Kimi features was '+t.kimi.aligned.toFixed(3)+
      '. Shuffling training pairs gave '+t.kimi.shuffled.toFixed(3)+'.');
    put('bytes',key==='margin'?'Median batch times after the Ergo prefix were '+t.timing.host.toFixed(2)+
      ' ms for the host alone, '+t.timing.all.toFixed(2)+' ms for always mixing and '+t.timing.selective.toFixed(2)+
      ' ms for selective calls. All weights were already in memory.':
      mb(t.source)+' MB of expert tensors became '+mb(t.packed)+' MB of projected int8 weights, scales, routers and encoder.'+
      (t.bundleBytes?' The local file with readouts occupied '+mb(t.bundleBytes)+' MB.':'')+' The Ergo front end is extra.');
  }
  function row() {
    const t=data.panel[el('prompt').value];
    const index=Number(el('layer').value)-1;
    const block=t.layers[index];
    const peak=Math.max(...t.layers.map(s=>s.experts));
    el('layers').replaceChildren();
    t.layers.forEach((s,i)=>{
      const column=document.createElement('i');
      column.style.height=Math.max(3,s.experts*100/peak)+'%';
      if(i===index) column.className='selected';
      el('layers').append(column);
    });
    put('which','Block '+(index+1)+' of '+t.layers.length+' · '+block.experts+' routed experts');
    put('row',index? (100*block.active/block.available).toFixed(1)+'% of routed channels active. '+
      mb(block.skipped)+' MB of shared weights skipped during expansion. '+block.built+' expert layouts built.':
      'Dense first block. Routing begins at the next block.');
    put('hash',block.last);
  }
  function prompt() {
    const t=data.panel[el('prompt').value];
    const n=t.positions*t.layers.length;
    put('text',t.prompt+' · '+t.positions+' tokens including BOS');
    put('matches',n+' / '+n+' exact');
    el('timing').replaceChildren();
    for(const key of ['ordered','live'])bar('timing',key==='ordered'?'Ordered':'Adaptive',
      t[key],Math.max(t.live,t.ordered),(t[key]/1000).toFixed(2)+' s',key==='live');
    put('cost','Paired run including reads took '+t.seconds.toFixed(1)+' s and reserved '+
      (t.charged/1e9).toFixed(2)+' GB in range requests. Peak transformed cache was '+
      (t.peak/1048576).toFixed(2)+' MiB.');
    el('layer').max=t.layers.length;
    el('layer').value=t.layers.length;
    row();
  }
  el('panel').onchange=study;
  el('prompt').onchange=prompt;
  el('layer').oninput=row;
  study();
  prompt();
}
(window.offlineResults ? Promise.resolve(window.offlineResults) :
  fetch('online.json').then(r=>r.json())).then(render).catch(()=>{
    put('error','Could not load the trials. Open the raw records below.');
  });
