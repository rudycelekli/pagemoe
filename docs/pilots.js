'use strict';
const el = id=>document.getElementById(id);
function add(id,label,v,text,focus) {
  const row=document.createElement('div');
  row.className='row'+(focus?' focus':'');
  const track=document.createElement('div'),fill=document.createElement('i'),number=document.createElement('small');
  track.className='rail';
  fill.style.width=(100*v)+'%';
  track.append(fill);
  number.textContent=text;
  row.append(label,track,number);
  el(id).append(row);
}
function show({science:s,subjects,correct,early}){
  function models(){
    const keys=s.proposals[el('model').value]||Object.keys(s.validation);
    el('methods').replaceChildren();
    for(const k of [...keys].sort((a,b)=>s.validation[b]-s.validation[a])){
      add('methods',k,s.validation[k],s.validation[k].toFixed(3),s.selected===k);
    }
  }
  el('model').onchange=models;
  models();
  el('count').textContent=s.atLeast+' of '+s.null.length;
  for(const v of s.null){
    const bar=document.createElement('i');
    bar.style.height=100*v+'%';
    bar.title=v.toFixed(4);
    if(v>=s.replay)bar.className='above';
    el('dots').append(bar);
  }
  const line=document.createElement('span');
  line.style.bottom=100*s.replay+'%';
  el('dots').append(line);
  el('null').textContent='The dashed line is the local score with real labels ('+s.replay.toFixed(3)+'). Each bar shows the best of the same six methods on a different shuffle.';
  for(const name of Object.keys(subjects).sort())el('subject').add(new Option(name,name));
  function answers(){
    const key=el('subject').value, scores=subjects[key]||correct, total=key==='all'?70:5;
    el('answers').replaceChildren();
    const names={qwen3:'Qwen3',qwen25:'Qwen2.5',smol:'SmolLM2',majority:'Majority',probabilities:'Mean probabilities'};
    for(const [k,name] of Object.entries(names))add('answers',name,scores[k]/total,scores[k]+'/'+total,k==='majority');
  }
  el('subject').onchange=answers;
  answers();
  el('calls').textContent=early+' of 210';
}
fetch('pilots.json').then(r=>r.json()).then(show).catch(()=>{
  el('error').textContent='Unable to load the pilot data. See the linked methods and records.';
});
