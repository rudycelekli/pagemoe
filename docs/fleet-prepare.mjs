import {range,page} from './expert-source.mjs';
import {pageBytes,splitPage} from './expert-compact.mjs';
import {accumulate} from './expert.mjs';
import {pack,mix} from './fleet-pack.mjs';
import {demoRequests,ids} from './fleet-demo.mjs';
import {sha} from './window-core.mjs';
async function prepare(folder,id,spec,requests,ys){
  const chunks=await Promise.all(spec.parts.map(range));
  const norm=chunks.pop(),raw=new Uint8Array(128*pageBytes);
  let at=0;
  for(let i=0;i<128;i++)for(const part of page(chunks,i)){raw.set(part,at);at+=part.length;}
  const packed=await pack(folder,id,raw,norm,spec);
  for(const [j,r] of requests.entries()){
    const index=r.ids.indexOf(id);
    if(index===-1)continue;
    const y=new Float64Array(8192);
    for(let offset=0;offset<raw.length;offset+=pageBytes)
      accumulate(splitPage(raw.subarray(offset,offset+pageBytes)),r.x,y);
    mix(ys[j],y,new Float32Array(norm.buffer,norm.byteOffset,8192),r.p[index]);
  }
  return packed;
}
self.onmessage=async({data:{count,folder}})=>{
  try{
    const manifest=await (await fetch('fleet-ranges.json')).json();
    const requests=demoRequests(count),ys=requests.map(()=>new Float64Array(8192));
    const entries=[];
    for(const id of ids.slice(0,count).sort((a,b)=>a-b)){
      postMessage({status:'Preparing expert '+id+' · '+(entries.length+1)+' of '+count});
      entries.push(await prepare(folder,id,manifest[id],requests,ys));
    }
    postMessage({entries,expected:await Promise.all(ys.map(sha))});
  }catch(e){postMessage({error:e.message});}
};
