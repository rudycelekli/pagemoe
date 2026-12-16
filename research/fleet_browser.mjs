import {pack,width} from './fleet-pack.mjs';
import {run} from './fleet-run.mjs';
import {methods} from './fleet-core.mjs';
import {sha,MiB,verify} from './window-core.mjs';
import {accumulate} from './expert.mjs';
import {pageBytes,splitPage} from './expert-compact.mjs';

let folder,requests,ys;
const entries=[];
export async function init(config){
  folder=await (await navigator.storage.getDirectory()).getDirectoryHandle('test',{create:true});
  requests=config.map(r=>({...r,x:Float32Array.from(r.x)}));
  ys=requests.map(()=>new Float64Array(width));
  return await Promise.all(requests.map(r=>sha(r.x)));
}
export async function add(id,file){
  verify(entries.length===0||entries.at(-1).id<id);
  const bytes=await file.arrayBuffer(),raw=new Uint8Array(bytes,0,pageBytes*128);
  const scale=new Float32Array(bytes,raw.length,width);
  const start=performance.now();
  const result=await pack(folder,id,raw,scale);
  const install=performance.now()-start;
  entries.push(result);
  // Independent uncompressed reference. Ascending expert order, as in engine.py.
  for(const [i,r] of requests.entries()){
    const j=r.ids.indexOf(id);
    if(j<0)continue;
    const y=new Float64Array(width);
    for(let k=0;k<raw.length;k+=pageBytes)accumulate(splitPage(raw.subarray(k,k+pageBytes)),r.x,y);
    const div=Math.sqrt(y.reduce((s,v)=>s+v*v,0)/width+1e-12);
    for(let k=0;k<width;k++)ys[i][k]+=y[k]/div*scale[k]*r.p[j];
  }
  const {size,rawHash,compact,blocks}=result;
  return {id,size,rawHash,compact,install,blocks:blocks.length,scale:await sha(scale)};
}
export async function trial(method){
  verify([...methods,'queue','eager','guided'].includes(method));
  const {ys:actual,...result}=await run(entries,requests,method,3*MiB);
  verify(ys.length===actual.length&&ys.every((y,i)=>y.every((v,j)=>Number.isFinite(v)&&Object.is(v,actual[i][j]))));
  return result;
}
export async function finish(){
  const outputs=await Promise.all(ys.map(sha));
  await (await navigator.storage.getDirectory()).removeEntry('test',{recursive:true});
  return {outputs,reference:ys.map(y=>Array.from(y))};
}
