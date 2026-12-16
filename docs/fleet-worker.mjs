import {bank} from './fleet-core.mjs';
import {verify} from './window-core.mjs';

import {queued} from './fleet-queue.mjs';
let engine,schedule;
const handles=new Map();
function close(){
  for(const e of handles.values())e.file.close();
  handles.clear();
}
self.onmessage=async({data})=>{
  try{
    if(data.entries){
      const r=await fetch(new URL('expert-fleet.wasm',import.meta.url));
      verify(r.ok,'Missing execution module');
      const module=await WebAssembly.compile(await r.arrayBuffer());
      for(const e of data.entries){
        const file=await e.source.createSyncAccessHandle();
        handles.set(e.id,{...e,file});
      }
      schedule=data.method;
      const inner={queue:'group',eager:'group',guided:'predict'}[schedule]??schedule;
      engine=bank(module,handles,data.limit,inner);
      postMessage({ready:true});
      return;
    }
    const result=['queue','eager','guided'].includes(schedule)?
      await queued(engine,data.tile,schedule==='guided'):await engine.run(data.tile,data.more);
    if(!data.more)close();
    postMessage(result,result.ys.map(y=>y.buffer));
  }catch(e){close();postMessage({error:e.message});}
};
