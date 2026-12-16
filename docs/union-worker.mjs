import {openBank} from './chain.mjs';
import {fixture} from './chain-fixture.mjs';
import {runAdaptive} from './adaptive-run.mjs';

self.onmessage=async ({data:file})=>{
  try{
    const bank=file?await openBank(file):await fixture(16,4);
    if(file&&!bank.seal)throw Error('Select a file built by research.union_trial.');
    const mod=await WebAssembly.compileStreaming(fetch('./adaptive.wasm'));
    let expected;
    const times=[];
    for(const method of ['joined','forecast']){
      const row=await runAdaptive(mod,bank,method,({layer})=>postMessage({method,layer,depth:bank.depth}));
      const key=JSON.stringify(row.checkpoints.map(s=>[s.hashes,s.routes]));
      expected??=key;
      if(key!==expected)throw Error('Schedules differ');
      times.push(row.ms);
    }
    postMessage({times,depth:bank.depth,real:Boolean(file)});
  }catch(e){postMessage({error:e.message});}
};
