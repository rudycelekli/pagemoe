'use strict';
const el = id => document.getElementById(id);
const names = {qwen3:'Qwen3', qwen25:'Qwen2.5', fixed:'Fixed tools', relay:'Team'};
const mib = n => Math.round(n / 2**20) + ' MiB';
function bar(target, label, ratio, value, focus) {
  const row = document.createElement('div'), track = document.createElement('div');
  const fill = document.createElement('i'), number = document.createElement('small');
  row.className = 'row' + (focus ? ' focus' : '');
  track.className = 'rail';
  fill.style.width = (100*ratio) + '%';
  number.textContent = value;
  track.append(fill);
  row.append(label,track,number);
  el(target).append(row);
}
function show({memory,official,advice,synthetic,refinement,mac}) {
  const m = memory.methods;
  const labels = {mapped:'Both loaded', qwen3:'Qwen3 loaded', qwen25:'Qwen2.5 loaded',stream:'Stream in turn',branch:'One layer at a time'};
  function compare(){
    const key = el('measure').value;
    const rows = Object.keys(labels).filter(k=>m[k][key]!==undefined);
    const max = Math.max(...rows.map(k=>m[k][key]));
    el('bars').replaceChildren();
    for(const k of rows) {
      const v = m[k][key];
      const value = key==='seconds' ? v.toFixed(1)+' s' : key==='peak' ? mib(v) : (v/1e9).toFixed(2)+' GB';
      bar('bars',labels[k],v/max,value,k==='branch');
    }
    el('measureNote').textContent = {
      peak:'Peak resident memory of the inference worker. The two single-model runs rank half as many prompts each.',
      seconds:'One ordered run including model loading and scoring. Times add across sequential workers. Both singles do half as many rankings.',
      bytes:'Bytes requested by PageMoE during scoring. Physical disk traffic may differ. Mapped reads and initial file checks are excluded.'
    }[key];
  }
  el('measure').onchange=compare;
  compare();
  el('reduction').textContent = (100*(1-m.branch.peak/m.mapped.peak)).toFixed(1)+'% less RAM';
  el('finding').textContent = 'Peak worker memory fell from '+mib(m.mapped.peak)+' with both models loaded to '+mib(m.branch.peak)+' with the new scoring path.';
  el('matches').textContent = memory.equal+' of 8 probability vectors matched exactly on the Linux host. '+memory.rankings+' of 4 strategy rankings agreed across the Mac, Linux replay and official trials.';
  const laptop = mac.methods;
  el('mac').textContent = 'On a 24 GiB M4 Pro Mac, peak worker memory fell from '+mib(laptop.mapped.peak)+' to '+mib(laptop.branch.peak)+'. All '+mac.equal+' probability vectors matched. The new method took '+Math.round(laptop.branch.seconds)+' s versus '+Math.round(laptop.stream.seconds)+' s for ordinary streaming. Background workloads differed. A low-memory laptop test is still needed.';
  function task(){
    const spin = el('task').value==='spin', data = official[el('task').value];
    el('trials').replaceChildren();
    for(const [key,label] of Object.entries(names)){
      const row = document.createElement('tr'), r = data[key];
      if(key==='relay')row.className='active';
      for(const v of [label,r.selected.map(i=>i+1).join(' + '),r.seconds.toFixed(1)+' s',r.grade]){
        const cell = document.createElement('td');
        cell.textContent=v;
        row.append(cell);
      }
      el('trials').append(row);
    }
    el('challenge').textContent=spin?'Find six minimum-energy configurations':'Protect sensitive entries in linked tables';
    el('result').textContent=Object.values(official).reduce((sum,r)=>sum+r.relay.grade,0)+' / 2 solved';
    el('taskNote').textContent=spin?'Lower energy is better. Across the six grids, fixed tools reached '+data.fixed.metric.toLocaleString('en-US')+' and the team reached '+data.relay.metric.toLocaleString('en-US')+'. The verifier required the exact minimum on every grid.':'All four proposed programs failed the hidden evaluation. The binary grade gives no reliable diagnosis of the cause.';
    el('officialPeak').textContent='The original team scoring worker peaked at '+mib(data.relay.peak)+' here. The optimized replay above was a separate experiment.';
  }
  el('task').onchange=task;
  task();
  function answer(){
    const key=el('mode').value, live=key==='relay', c=advice.correct;
    const methods=live?{qwen3:'Qwen3 raw',qwen25:'Qwen2.5 raw',receiver:'Qwen3 calibrated',donor:'Qwen2.5 calibrated',relay:'Team',shifted:'Shifted advice'}:{receiver:'Qwen3 calibrated',distilled:'Learned correction',scrambled:'Scrambled teacher'};
    el('scores').replaceChildren();
    for(const [k,label] of Object.entries(methods))bar('scores',label,c[k]/84,c[k]+'/84',k===key);
    const {fixes,harms,p}=advice.pairs[key+'-receiver'], diff=fixes-harms;
    el('delta').textContent=(diff>0?'+':'')+diff+' correct';
    el('paired').textContent=fixes+' mistakes fixed, '+harms+' new mistakes. Two-sided paired sign test p = '+p.toFixed(3)+'.';
    el('explanation').textContent=live?'Qwen2.5 sent one byte per answer option. '+advice.exact+' of 84 team decisions matched full-precision advice. Both models still ran.':'Only Qwen3 ran on each target question for this comparison. A 14-byte correction was learned from Qwen2.5 preferences on 65 earlier examples outside the target subject.';
  }
  el('mode').onchange=answer;
  answer();
  el('precision').textContent='We replayed the same scores and requested more detail on '+refinement.requested+' questions where rounding could change the winner. This matched '+refinement.equal+' of 84 full-precision decisions and reached '+refinement.correct+' correct, tying raw Qwen3. Counting requests and replies, the method used '+refinement.total.toLocaleString('en-US')+' bytes. A simple 16-bit control matched '+refinement.halfEqual+' decisions in '+(refinement.full/4).toLocaleString('en-US')+' bytes without a return trip.';
  const mixed=synthetic.mixed;
  el('merge').textContent='Merging connected regions from different searches improved on the better parent in '+mixed.merged+' of 64 trials.';
  el('repair').textContent='On 64 fresh grids, we used 64 bytes to mark disagreements. Compared with shuffled marks, the guided repairs won '+mixed.wins+' times, tied '+(64-mixed.wins-mixed.losses)+' and lost '+mixed.losses+'. Choosing the least stable sites worked better on average.';
}
fetch('science-team.json').then(r=>r.json()).then(show).catch(()=>{
  el('error').textContent='Could not load the results. Open the linked measurements below.';
});
