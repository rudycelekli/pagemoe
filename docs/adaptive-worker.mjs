import {openBank} from './chain.mjs';
import {fixture} from './chain-fixture.mjs';
import {runAdaptive} from './adaptive-run.mjs';
import {saveTimings,loadTimings} from './device-timing.mjs';
import {verify} from './window-core.mjs';

self.onmessage=async ({data:{file,record}})=>{
  try{
    const bank=file?await openBank(file):await fixture(5,4,true);
    verify(bank.dual&&bank.ids.length===4,'Choose a file built with --adaptive.');
    const engine=file?'chrome':'synthetic';
    const profile=record?loadTimings(record,4,engine):null;
    const module=await WebAssembly.compileStreaming(fetch('./adaptive.wasm'));
    const results=[];
    const modes=['joined',profile?'reuse':'learn'];
    for(const method of modes){
      const progress=step=>postMessage({method,layer:step.layer,depth:bank.depth,time:step.ms});
      results.push(await runAdaptive(module,bank,method,progress,undefined,profile));
    }
    const key=r=>JSON.stringify(r.checkpoints.map(s=>[s.hashes,s.routes]));
    verify(key(results[0])===key(results[1]),'Route or output mismatch');
    const choices=results[1].policy.choices;
    postMessage({results,ids:bank.ids,record:choices.queue?saveTimings(choices,4,engine):null});
  }catch(e){postMessage({error:e.message});}
};
