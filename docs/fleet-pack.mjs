import {compile} from './expert-compact.mjs';
import {sha,verify} from './window-core.mjs';

export const width=8192,slotBytes=524288;

// The model's 32-neuron scale groups stay intact. Pack as many consecutive
// groups as fit per slot. The last block also carries the FP32 norm scale.
export async function pack(folder,id,raw,norm,expected){
  verify(raw.length===35651584&&norm.byteLength===width*4);
  const rawHash=await sha(raw);
  verify(!expected||rawHash===expected.raw);
  const layout=compile(raw,'compact');
  const body=new Blob(layout.pages);
  const compact=await sha(await body.arrayBuffer());
  verify(!expected||compact===expected.compact);
  const blocks=[];
  let at=0,n=0;
  function flush(){
    if(n)blocks.push({at,size:n,weights:n});
    at+=n;n=0;
  }
  for(const p of layout.pages){
    if(n+p.length>slotBytes)flush();
    n+=p.length;
  }
  flush();
  blocks.push({at,size:n+norm.byteLength,weights:n});
  const blob=new Blob([body,norm]);
  for(const b of blocks)b.hash=await sha(await blob.slice(b.at,b.at+b.size).arrayBuffer());
  const source=await folder.getFileHandle('e'+id,{create:true});
  const writer=await source.createWritable();
  try{await writer.write(blob);await writer.close();}
  catch(e){await writer.abort().catch(()=>{});throw e;}
  return {id,source,blocks,size:blob.size,rawHash,compact};
}

export function mix(dest,y,scale,p){
  verify(dest.length===width&&y.length===width&&scale.length===width&&Number.isFinite(p)&&p>0);
  let square=0;
  for(let i=0;i<width;i++)square+=y[i]*y[i];
  const rms=Math.sqrt(square/width+1e-12);
  for(let i=0;i<width;i++)dest[i]+=y[i]/rms*scale[i]*p;
}
