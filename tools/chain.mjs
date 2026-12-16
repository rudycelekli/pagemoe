// Node 22+ runs the same arithmetic and bank reader as Chrome.
import {openAsBlob,readFileSync} from 'node:fs';
import {execute,openBank} from '../docs/chain.mjs';
if(!process.argv[2])throw Error('Usage: node tools/chain.mjs path/to/prompt.pmx');
const start=performance.now();
const bank=await openBank(await openAsBlob(process.argv[2]));
const module=await WebAssembly.compile(readFileSync(new URL('../docs/chain.wasm',import.meta.url)));
const setup=performance.now()-start;
for(const method of process.argv.slice(3).length?process.argv.slice(3):['packed']){
  const result=await execute(module,bank,method,step=>{
    console.error('Block',step.layer,'finished in',Math.round(step.ms),'ms');
  });
  console.log(JSON.stringify({...result,setup,version:process.version,peakRSSKiB:process.resourceUsage().maxRSS,
    ids:bank.ids,index:bank.digest}));
}
