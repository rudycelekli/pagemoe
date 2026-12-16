import {range,page} from './expert-source.mjs';
import {compile,pageBytes} from './expert-compact.mjs';
import {verify,sha} from './window-core.mjs';

// Only the preparation worker needs the original expert. Exit it before timing.
self.onmessage=async({data:{source,manifest,entry}})=>{
  try{
    const specs=await (await fetch('expert-ranges.json')).json();
    verify(specs.length===20);
    const parts=await Promise.all(specs.slice(16).map(range));
    const raw=new Uint8Array(128*pageBytes);
    let pos=0;
    for(let i=0;i<128;i++)for(const part of page(parts,i)){raw.set(part,pos);pos+=part.length;}
    verify(pos===raw.length&&await sha(raw)===source);
    postMessage({status:'Building and checking the compact file…'});
    const blob=new Blob(compile(raw,'compact').pages);
    verify(blob.size===manifest.size&&await sha(await blob.arrayBuffer())===manifest.hash);
    const writer=await entry.createWritable();
    try{await writer.write(blob);await writer.close();}
    catch(e){await writer.abort().catch(()=>{});throw e;}
    postMessage({done:true});
  }catch(e){postMessage({error:e.message});}
};
