import {allocate,verify} from './window-core.mjs';
const now=()=>performance.now();
let handle;
self.onmessage=async({data})=>{
  try{
    const {source,manifest,mode,limit,serial,progressive,inputs}=data;
    const start=now();
    const response=await fetch(new URL('expert-window.wasm',import.meta.url));
    verify(response.ok,'Wasm unavailable');
    const module=await WebAssembly.compile(await response.arrayBuffer());
    handle=await source.createSyncAccessHandle();
    const kernel=allocate(module,manifest,limit,mode,serial,progressive);
    const setup=now()-start;
    for(let i=0;i<inputs.length;i++){
      const t=now();
      const {bytes,y}=await kernel.project(handle,inputs[i]);
      const ms=now()-t;
      if(i===inputs.length-1){handle.close();handle=null;}
      postMessage({i,bytes,ms,y,setup,memory:kernel.memory,kept:kernel.kept,blocks:kernel.blocks},[y.buffer]);
    }
  }catch(e){
    handle?.close();
    postMessage({error:e.message});
  }
};
