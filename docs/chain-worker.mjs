import {execute,openBank} from './chain.mjs';
import {fixture} from './chain-fixture.mjs';

self.onmessage=async ({data:file})=>{
  try{
    const module=await WebAssembly.compileStreaming(fetch('./chain-fast.wasm'));
    const bank=file?await openBank(file):await fixture();
    if(bank.depth!==3)throw Error("This lab runs three blocks. Choose the device calibration lab for deeper adaptive files.");
    const results=[];
    for(const method of ['packedSerial','packed']){
      const result=await execute(module,bank,method,step=>postMessage({method,step}));
      results.push(result);
    }
    const signature=result=>JSON.stringify(result.checkpoints.map(c=>[c.routes,c.hashes]));
    if(signature(results[0])!==signature(results[1]))throw Error('Different routes or layer output bits');
    postMessage({results,ids:bank.ids});
  }catch(e){postMessage({error:e.message});}
};
