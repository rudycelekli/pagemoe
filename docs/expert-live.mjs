// Browser-only demonstration. Uses small disjoint training slices and synthetic inputs.
// See research/expert_trial.py for the separate real-prompt benchmark.
import {distribution,table,compress,restore,quantize,unpackPage,accumulate,fp4} from './expert.mjs';

import {indexPage,select} from './expert-select.mjs';
import * as bank from './expert-bank.mjs';

const url='https://huggingface.co/Amazon-FMR/Ergo/resolve/6c3135eb42c8ef2ae46eb693e1a503f57432ff26/model-00003-of-00065.safetensors';
const width=8192;
async function range([start,size,hash]){
  if(!Number.isSafeInteger(start)||start<0||!Number.isInteger(size)||size<1||size>16777216)
    throw Error('Invalid range');
  const end=start+size-1;
  const r=await fetch(url,{headers:{Range:'bytes='+start+'-'+end},credentials:'omit',referrerPolicy:'no-referrer'});
  if(r.status!==206||r.headers.get('Content-Range')!=='bytes '+start+'-'+end+'/9711093768'){
    await r.body?.cancel();
    throw Error('The source did not serve the requested range. No full shard will be loaded.');
  }
  const reader=r.body.getReader(),bytes=new Uint8Array(size);
  let p=0;
  while(true){
    const {done,value}=await reader.read();
    if(done)break;
    if(p+value.length>size){await reader.cancel();throw Error('Oversize response');}
    bytes.set(value,p);p+=value.length;
  }
  const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),v=>v.toString(16).padStart(2,'0')).join('');
  if(p!==size||digest!==hash)throw Error('Expert verification failed.');
  return bytes;
}
const distances=Array.from({length:256},(_,a)=>Float64Array.from({length:256},(_,b)=>
  (fp4[a&15]-fp4[b&15])**2+(fp4[a>>4]-fp4[b>>4])**2));
function best(values){
  let i=0;
  for(let j=1;j<values.length;j++)if(values[j]>values[i])i=j;
  return i;
}
export function book(counts,b){
  const pairs=[best(counts)],near=distances[pairs[0]].slice();
  while(pairs.length<4**b){
    const next=best(near.map((d,i)=>d*counts[i]));
    pairs.push(next);
    for(let j=0;j<256;j++)near[j]=Math.min(near[j],distances[next][j]);
  }
  const assign=()=>distances.map(d=>best(pairs.map(c=>-d[c])));
  for(let k=0;k<12;k++){
    const map=assign();
    let changed=false;
    for(let c=0;c<pairs.length;c++){
      let mass=0;
      const costs=new Float64Array(256);
      for(let v=0;v<256;v++)if(map[v]===c&&counts[v]){
        mass+=counts[v];
        for(let j=0;j<256;j++)costs[j]-=counts[v]*distances[v][j];
      }
      if(mass){
        const id=best(costs);
        if(id!==pairs[c])changed=true;
        pairs[c]=id;
      }
    }
    if(!changed)break;
  }
  return {pairs,map:assign()};
}
export function allocate(cost){
  const budget=2*cost.length,back=[];
  let prev=new Float64Array(budget+1).fill(Infinity);
  prev[0]=0;
  for(const row of cost){
    if(row.length!==9||!row.every(Number.isFinite))throw Error('Bad score');
    const next=new Float64Array(budget+1).fill(Infinity),which=new Uint8Array(budget+1);
    for(let k=0;k<9;k++){
      const delta=Math.floor(k/3)+k%3;
      for(let i=delta;i<=budget;i++){
        const v=prev[i-delta]+row[k];
        if(v<next[i]){next[i]=v;which[i]=k;}
      }
    }
    prev=next;back.push(which);
  }
  let i=budget;
  return back.reverse().map(w=>{
    const k=w[i],a=Math.floor(k/3),d=k%3;
    i-=a+d;
    return [2+a,2+d];
  }).reverse();
}
function probe(seed){
  return Float32Array.from({length:width},()=>{
    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
    return seed/2147483648-1;
  });
}
function diff(y,z){
  let loss=0,energy=0;
  for(let j=0;j<y.length;j++){loss+=(y[j]-z[j])**2;energy+=y[j]**2;}
  return {loss,energy};
}
function project(page,input){
  const out=new Float64Array(width);
  accumulate(page,input,out);
  return out;
}
function costs(p,books,inputs){
  const variants=[2,3,4].map(b=>unpackPage(quantize(p,books,b,b),books,width));
  const reference=inputs.map(x=>project(p,x));
  return Array.from({length:9},(_,k)=>{
    const [u,s]=variants[Math.floor(k/3)], [,,d,t]=variants[k%3];
    return inputs.reduce((v,x,i)=>v+diff(reference[i],project([u,s,d,t],x)).loss,0);
  });
}
function page([u,s,d,t],i){
  const down=new Uint8Array(16*width),exp=new Uint8Array(width);
  for(let j=0;j<width;j++){
    const p=(128*j+i)*16;
    down.set(d.subarray(p,p+16),j*16);
    exp[j]=t[j*128+i];
  }
  return [u.subarray(i*16*width,(i+1)*16*width),s.subarray(i*width,(i+1)*width),down,exp];
}

export async function run(status){
  const ranges=await (await fetch('expert-ranges.json')).json();
  if(ranges.length!==20)throw Error('Incomplete manifest');
  const fit=bank.trainer();
  const counts=Array.from({length:4},()=>new Float64Array(256));
  const conditional=[0,1].map(()=>Array.from({length:16},()=>new Float64Array(256)));
  const parts=[];
  for(let i=0;i<20;i+=4){
    status(i<16?'Fitting shared tables · expert '+(i/4+1)+' of 4':'Loading expert 40…');
    const group=await Promise.all(ranges.slice(i,i+4).map(range));
    if(i<16){
      // The down training slice has 64 full rows. Give the trainer
      // its 128 pages of 16 contiguous bytes per row, not adjacent rows.
      const [u,s,d,t]=group;
      const reordered=new Uint8Array(d.length);
      for(let r=0;r<64;r++)for(let col=0;col<128;col++){
        const a=r*2048+col*16;
        reordered.set(d.subarray(a,a+16),16*(r+col*64));
      }
      // Split down slices by column-pair position. Up rows are observed
      // separately, as each row contains all 256 of its own scales.
      // Repeating every up slice equally preserves its empirical distribution.
      for(let col=0;col<128;col++){
        fit.observe(u,s,reordered.subarray(col*1024,col*1024+1024),t.filter((_,i)=>i%128===col));
      }
      group.forEach((a,j)=>{for(const v of a)counts[j][v]++;});
      for(const k of [0,2]){
        const data=group[k],s=group[k+1];
        for(let j=0;j<data.length;j++)conditional[k/2][s[j>>4]&15][data[j]]++;
      }
    }
    else parts.push(...group);
  }
  const learned=fit.finish();
  const tables=counts.map(c=>table(distribution(c)));
  const byScale=tables.slice();
  for(const k of [0,2])byScale[k]=conditional[k/2].map(c=>
    c.reduce((a,b)=>a+b,0)<4096?tables[k]:table(distribution(c)));
  const books=[0,2].map(j=>({2:book(counts[j],2),3:book(counts[j],3)}));
  const calibration=[probe(11),probe(17)];
  const cost=[];
  for(let i=0;i<128;i++){
    if(i%8===0)status('Calibrating · '+i+' of 128 pages');
    cost.push(costs(page(parts,i),books,calibration));
  }
  const schedule=allocate(cost);
  const y=()=>new Float64Array(width);
  const outputs={raw:y(),exact:y(),indexed:y(),bank:y(),fixed:y(),adaptive:y()};
  let read=34*512+512;
  let bankRead=read;
  const sizes={bank:read,raw:0,exact:2048+128*4,indexed:read,fixed:160,adaptive:160};
  const x=probe(83);
  let equal=true;
  for(let i=0;i<128;i++){
    if(i%8===0)status('Verifying · '+i+' of 128 pages');
    const p=page(parts,i),compressed=compress(p,tables),restored=restore(compressed,tables,width);
    const coded=bank.indexPage(p,learned);
    sizes.bank+=coded.length;
    bankRead+=bank.select(coded,learned,x,outputs.bank).read;
    const decoded=bank.restore(coded,width,learned);
    sizes.exact+=compressed.length;
    const indexed=indexPage(p,byScale);
    sizes.indexed+=indexed.length;
    read+=select(indexed,byScale,x,outputs.indexed).read;
    for(let m=0;m<4;m++){
      sizes.raw+=p[m].length;
      for(let j=0;j<p[m].length;j++)if(restored[m][j]!==p[m][j]||decoded[m][j]!==p[m][j])equal=false;
    }
    accumulate(p,x,outputs.raw);
    accumulate(restored,x,outputs.exact);
    for(const k of ['fixed','adaptive']){
      const v=quantize(p,books,...(k==='fixed'?[3,3]:schedule[i]));
      sizes[k]+=v.length;
      accumulate(unpackPage(v,books,width),x,outputs[k]);
    }
  }
  if(!equal||!outputs.raw.every((v,i)=>Object.is(v,outputs.exact[i])&&Object.is(v,outputs.indexed[i])&&Object.is(v,outputs.bank[i]))||sizes.fixed!==sizes.adaptive)
    throw Error('Verification failed');
  const errors={};
  for(const k of Object.keys(outputs)){
    const {loss,energy}=diff(outputs.raw,outputs[k]);
    if(!Number.isFinite(loss/energy))throw Error('Invalid output');
    errors[k]=loss/energy;
  }
  return {sizes,errors,read,bankRead,changed:schedule.filter(([a,b])=>a!==3||b!==3).length};
}
if(typeof WorkerGlobalScope!=='undefined'&&self instanceof WorkerGlobalScope){
  self.onmessage=async()=>{
    try{postMessage({result:await run(status=>postMessage({status}))});}
    catch(e){postMessage({error:e.message});}
  };
}
