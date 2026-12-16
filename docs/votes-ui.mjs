import {unpack, classify, topics} from './votes.mjs';
const el=id=>document.getElementById(id);
const put=(id,text)=>{el(id).textContent=text;};
const examples={
  Science:'Astronomers discovered a planet orbiting a distant star.',
  Business:'Shares rose as the company reported record profits for the quarter.',
  Sports:'A rookie striker scored twice in the final minutes of the tournament.',
  World:'Leaders gather for peace talks at the United Nations.'
};
let bank;
function bar(where,name,value,max,focus) {
  const line=document.createElement('div');
  line.className=focus?'row focus':'row';
  const caption=document.createElement('span'),rail=document.createElement('div'),fill=document.createElement('i'),v=document.createElement('span');
  caption.textContent=name;
  rail.className='rail';
  fill.style.width=(100*Math.max(0,value)/max)+'%';
  rail.append(fill);
  v.textContent=value;
  line.append(caption,rail,v);
  el(where).append(line);
}
function predict() {
  if(!bank)return;
  const text=el('text').value;
  const {id,scores,matches}=classify(bank,text);
  put('outcome',topics[id]||'No clear winner');
  el('scores').replaceChildren();
  el('why').replaceChildren();
  for (const btn of el('picks').children)btn.setAttribute('aria-pressed',examples[btn.textContent]===text);
  topics.forEach((name,i)=>bar('scores',name,scores[i],Math.max(...scores,1),id===i));
  put('details',matches.length+' words matched. Bars show positive votes. '+(id<0?'Add more detail.':'Strongest words for this topic'));
  if(id<0)return;
  for(const w of matches.filter(w=>bank.get(w)[id]>0).sort((a,b)=>bank.get(b)[id]-bank.get(a)[id]).slice(0,4)){
    const token=document.createElement('span');
    token.textContent=w+' +'+bank.get(w)[id];
    el('why').append(token);
  }
}
function load(data) {
  bank=unpack(data);
  el('input').hidden=false;
  put('status',bank.size.toLocaleString('en-US')+' words · '+data.length.toLocaleString('en-US')+' bytes');
  predict();
}
for(const [name,text] of Object.entries(examples)) {
  const button=document.createElement('button');
  button.textContent=name;
  button.onclick=()=>{el('text').value=text;predict();};
  el('picks').append(button);
}
el('text').oninput=predict;
el('file').onchange=async()=>{
  const file=el('file').files[0];
  if(!file)return;
  el('file').disabled=true;
  try {
    if(file.size>1048576)throw Error();
    load(new Uint8Array(await file.arrayBuffer()));
  }catch{
    bank=null;
    el('input').hidden=true;
    put('status','Invalid PMV1 file. Open a different file.');
    put('outcome','Waiting for a file');
    for(const key of ['scores','why','details'])el(key).replaceChildren();
  }finally{el('file').disabled=false;}
};
const names={words:'Word counts',ergo:'Ergo',kimi:'Kimi K2',smol:'SmolLM2',qwen3:'Qwen3',deepseek:'DeepSeek distill',qwen25:'Qwen2.5',coder:'Qwen Coder',equal:'Equal blend',global:'Shared weights',int8:'Compiled blend'};
function render(data){
  const result=()=>data[el('study').value];
  function omit(){
    const r=result(),k=el('remove').value,delta=r.correct.int8-r.correct['omit_'+k];
    put('difference','Refitting without '+names[k]+' got '+r.correct['omit_'+k]+' right. '+(delta===0?'That ties the compiled blend.':Math.abs(delta)+(delta>0?' fewer':' more')+' than the compiled blend.'));
  }
  function show(){
    const r=result(),p=r.paired[r.strongest];
    put('accuracy',(100*r.correct.int8/r.total).toFixed(2)+'%');
    put('delta','+'+(p.wins-p.losses));
    put('agreement',r.agreement.toLocaleString('en-US')+' / 2,048');
    el('comparison').replaceChildren();
    el('remove').replaceChildren();
    for(const k of r.arms){
      el('remove').add(new Option(names[k],k));
      bar('comparison',names[k],Math.max(r.correct[k],r.correct['alone_'+k]),r.total,false);
    }
    for(const k of ['equal','global','int8'])bar('comparison',names[k],r.correct[k],r.total,k==='int8');
    put('trade','Compared with '+names[r.strongest.replace('alone_','')]+' alone, combining sources fixed '+p.wins+' mistakes and introduced '+p.losses+'.');
    put('time','The Python build took '+r.build.toFixed(1)+' s. Loading took '+r.load.toFixed(1)+' ms. Scoring 2,048 items took '+r.warm.toFixed(1)+' ms at the median of seven warm passes.');
    if(r.additional) {
      const c=r.additional.correct;
      put('extra','On another 1,024 items the same file got '+c.votes+' right. Conventional word and character classifiers got '+c.word+' and '+c.char_wb+'. The gaps are inconclusive.');
    }else{
      put('extra','The two word groups beat shared weights by seven cases. That small gap is inconclusive.');
    }
    omit();
  }
  el('study').onchange=show;
  el('remove').onchange=omit;
  show();
}
async function start(){
  if(window.inlineBank){
    const gzip=Uint8Array.from(atob(window.inlineBank),c=>c.charCodeAt(0));
    const stream=new Blob([gzip]).stream().pipeThrough(new DecompressionStream('gzip'));
    load(new Uint8Array(await new Response(stream).arrayBuffer()));
    put('hint','The included file is ready. Your text stays on this device.');
    el('file').hidden=true;
    el('study').value=window.inlineStudy;
  }
  render(window.inlineData||await (await fetch('votes.json')).json());
}
start().catch(()=>put('status','Loading failed. Open a PMV1 file in a current browser.'));
