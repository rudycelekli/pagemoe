// Node 22+ uses positional reads for banks larger than 4 GiB.
import {open} from 'node:fs/promises';
import {readFileSync} from 'node:fs';
import {execute,openBank} from '../docs/chain.mjs';
import {fixture} from '../docs/chain-fixture.mjs';

const arg=process.argv[2];
if(!arg)throw Error('Usage: node tools/chain.mjs path/to/prompt.pmx | --self-test');
const start=performance.now();
const handle=arg==='--self-test'?null:await open(arg,'r');
try{
  const bank=handle?await openBank({
    size:(await handle.stat()).size,
    slice(a,b){return {async arrayBuffer(){
      const buf=new Uint8Array(b-a);
      const {bytesRead}=await handle.read(buf,0,b-a,a);
      if(bytesRead!==buf.length)throw Error('Short bank read');
      return buf.buffer;
    }};}
  }):await fixture();
  const methods=process.argv.slice(3);
  if(!methods.length)methods.push(...(handle?['simd']:['simdSerial','simd']));
  const module=methods.some(m=>!m.startsWith('simd'))?await WebAssembly.compile(readFileSync(new URL('../docs/chain.wasm',import.meta.url))):null;
  const simd=methods.some(m=>m.startsWith('simd'))?await WebAssembly.compile(
    readFileSync(new URL('../docs/chain-fast.wasm',import.meta.url))):null;
  const setup=performance.now()-start;
  let expected;
  for(const method of methods){
    const fast=['simd','simdSerial'].includes(method);
    const result=await execute(fast?simd:module,bank,fast?method.replace('simd','packed'):method,step=>{
      console.error('Block',step.layer,'finished in',Math.round(step.ms),'ms');
    });
    const key=JSON.stringify(result.checkpoints.map(s=>[s.hashes,s.routes]));
    expected??=key;
    if(key!==expected)throw Error('Layer outputs differ across layouts');
    if(process.stdout.isTTY){
      console.log(handle?'Ergo':'Synthetic',method,(result.ms/1000).toFixed(2)+' s',
        result.stats.scans+' expert scans',(result.stats.wasm/1048576).toFixed(2)+' MiB Wasm');
      if(method===methods.at(-1)&&methods.length>1)console.log('All routes and layer output bits match.');
    }else console.log(JSON.stringify({...result,method,setup,version:process.version,peakRSSKiB:process.resourceUsage().maxRSS,
      ids:bank.ids,index:bank.digest,synthetic:!handle}));
  }
}finally{await handle?.close();}
