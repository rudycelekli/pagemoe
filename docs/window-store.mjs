import {compile} from './expert-compact.mjs';
import {sha,verify,MiB} from './window-core.mjs';
export {sha,verify,MiB};
const now=()=>performance.now();
export async function install(folder,raw,kind){
  const before=now();
  const layout=compile(raw,kind);
  verify(layout.pages.length===128);
  const converted=now();
  const blob=new Blob(layout.pages),blocks=[];
  let at=0;
  for(let i=0;i<128;i+=4){
    const size=layout.pages.slice(i,i+4).reduce((n,p)=>n+p.length,0);
    blocks.push({at,size,hash:await sha(await blob.slice(at,at+size).arrayBuffer())});
    at+=size;
  }
  const manifest={blocks,size:blob.size,hash:await sha(await blob.arrayBuffer())};
  const source=await folder.getFileHandle(kind,{create:true});
  const stream=await source.createWritable();
  try{await stream.write(blob);await stream.close();}
  catch(e){await stream.abort().catch(()=>{});throw e;}
  return {source,manifest,convert:converted-before,install:now()-before};
}

export function measure(entry,inputs,{mode,limit,serial=false,progressive=false},signal){
  return new Promise((resolve,reject)=>{
    const source=entry.source,manifest=entry.manifest;
    const start=now(),worker=new Worker(new URL('window-worker.mjs',import.meta.url),{type:'module'});
    const times=[],bytes=[],outputs=[];
    let first;
    const stop=()=>{
      worker.terminate();
      clearTimeout(timer);
      signal?.removeEventListener('abort',cancel);
    };
    const fail=reason=>{stop();reject(Error(reason));};
    const cancel=()=>fail('Stopped');
    const timer=setTimeout(()=>fail('Storage test timed out'),90000);
    if(signal?.aborted)return cancel();
    signal?.addEventListener('abort',cancel,{once:true});
    worker.onerror=e=>fail(e.message||'Worker unavailable');
    worker.onmessage=({data:d})=>{
      const elapsed=now()-start;
      if(d.error)return fail(d.error);
      if(d.i!==times.length)return fail('Invalid output order');
      if(!d.i)first=elapsed;
      times.push(d.ms);bytes.push(d.bytes);outputs.push(d.y);
      if(times.length===inputs.length){
        stop();
        resolve({first,total:elapsed,times,bytes,outputs,memory:d.memory,kept:d.kept,blocks:d.blocks,setup:d.setup});
      }
    };
    try{worker.postMessage({source,manifest,inputs,limit,mode,serial,progressive});}
    catch(e){fail(e.message);}
  });
}
