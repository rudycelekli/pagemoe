const $=id=>document.getElementById(id);
const text=(id,v)=>{$(id).textContent=v;};
const seconds=ms=>(ms/1000).toFixed(2)+' s';
const gb=n=>(n/1e9).toFixed(2)+' GB';
const labels={reference:'Reference',union:'Union',pipeline:'Pipeline',forecast:'Forecast'};
function add(parent,tag,value='',cls=''){
  const node=document.createElement(tag);
  node.textContent=value;
  node.className=cls;
  parent.append(node);
  return node;
}
function inspect(data,layer){
  for(const [i,b] of Array.from($('layers').children).entries()){
    b.setAttribute('aria-pressed',String(i===layer));
  }
  const active=new Set(data.routes[layer-1]?.flat()||[]);
  const guess=data.predictions[layer-1];
  $('matrix').replaceChildren();
  for(let i=0;i<256;i++){
    const cell=add($('matrix'),'i','',(active.has(i)?'hit':'')+(i===guess?.id?' pred':''));
    cell.title='Expert '+i+(active.has(i)?' · selected':'')+(i===guess?.id?' · predicted':'');
  }
  text('active',active.size);
  text('trace',layer===0?'Block 0 is dense. Expert routing starts at block 1.':
    'Block '+layer+' · Expert '+guess.id+(guess.rank<0?' was absent. No speculative bytes were read.':
      ' was selected at position '+(1+guess.rank)+' in the execution queue.'));
}
let records;
function draw(){
  const data=records[$('case').value],metrics=data[$('host').value],t=metrics.table;
  const max=Math.max(...Object.values(t).map(r=>r.ms));
  $('bars').replaceChildren();
  for(const [key,label] of Object.entries(labels)){
    const line=add($('bars'),'div','','line');
    add(line,'strong',label);
    add(line,'b',gb(t[key].bytes)+' · '+seconds(t[key].ms));
    const bar=add(add($('bars'),'div','','track'),'div','',key==='union'?'primary':'');
    bar.style.width=(100*t[key].ms/max)+'%';
  }
  const delta=x=>Math.abs(100*x).toFixed(1)+'% '+(x>0?'less':'more');
  text('finding','Union took '+delta(metrics.layout)+' time than reference. Forecast took '+
    delta(metrics.prediction)+' time than the faster of union and pipeline.');
  text('setup','Disk · '+gb(data.setup.bundleBytes)+' → '+gb(data.setup.unionBytes)+
    '. Preparing and checking both files took '+data.setup.totalSeconds.toFixed(1)+' s.');
  text('guesses',data.predictions.filter(g=>g.rank>=0).length+' / '+data.predictions.length);
  $('layers').replaceChildren();
  for(let i=0;i<data.depth;i++){
    const b=add($('layers'),'button',String(i),i%4===3?'global':'');
    b.setAttribute('aria-label','Block '+i);
    b.onclick=()=>inspect(data,i);
  }
  inspect(data,1);
}
let worker;
function reset(){
  worker?.terminate();
  worker=null;
  $('run').disabled=$('file').disabled=$('clear').disabled=false;
  $('stop').hidden=true;
  $('clear').hidden=!$('file').files.length;
  text('run',$('file').files.length?'Compare local file':'Run synthetic comparison');
}
$('file').onchange=()=>{
  reset();
  text('note',$('file').files.length?'Reads will stay on this device.':'Synthetic weights use repeated tiles.');
};
$('clear').onclick=()=>{$('file').value='';$('file').onchange();};
$('stop').onclick=()=>{reset();text('note','Stopped. No comparison recorded.');};
$('run').onclick=()=>{
  $('run').disabled=$('file').disabled=$('clear').disabled=true;
  $('stop').hidden=false;
  text('note','Opening the test…');
  worker=new Worker(new URL('./union-worker.mjs',import.meta.url),{type:'module'});
  worker.onerror=e=>{reset();text('note','Stopped · '+e.message);};
  worker.onmessage=({data:d})=>{
    if(d.error){reset();text('note','Stopped · '+d.error);return;}
    if(d.times){
      reset();
      text('note',(d.real?'Local file':'Synthetic')+' · All routes and output bits matched at '+d.depth+
        ' blocks. Fixed '+seconds(d.times[0])+' · Forecast '+seconds(d.times[1])+'. One pass each, fixed first.');
    }else text('note',(d.method==='joined'?'Fixed':'Forecast')+' · '+(d.layer+1)+' / '+d.depth+' blocks');
  };
  worker.postMessage($('file').files[0]||null);
};
try{
  records=await (await fetch('./union.json')).json();
  draw();
  $('case').onchange=$('host').onchange=draw;
}catch{text('finding','Measurements unavailable. You can still run a local test.');}
