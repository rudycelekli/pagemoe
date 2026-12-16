// Node 22+ uses positional reads for banks larger than 4 GiB.
import {open,writeFile,readFile} from 'node:fs/promises';
import {saveTimings,loadTimings} from '../docs/device-timing.mjs';
import {readFileSync} from 'node:fs';
import {execute,openBank} from '../docs/chain.mjs';
import {variants,runAdaptive} from '../docs/adaptive-run.mjs';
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
  }):process.argv.slice(3).some(m=>variants.includes(m))?await fixture(5,4,true):await fixture();
  const args=process.argv.slice(3);
  function flag(name){
    const i=args.indexOf(name);
    if(i<0)return null;
    if(!args[i+1]||args[i+1].startsWith('--'))throw Error('Expected file after '+name);
    return args.splice(i,2)[1];
  }
  const save=flag('--save-profile'),load=flag('--profile');
  const engine=[handle?'node':'synthetic',process.version,process.platform,process.arch].join('-');
  const profile=load?loadTimings(JSON.parse(await readFile(load,'utf8')),bank.ids.length,engine):null;
  const methods=args;
  if(!methods.every(m=>['simd','simdSerial','rawSerial','rawQueue','compact','palette','packedSerial','packed',...variants].includes(m)))throw Error('Unknown method');
  if(save&&!methods.includes('learn'))throw Error('Use learn to save a profile');
  if(load&&!methods.includes('reuse'))throw Error('Use reuse with a profile');
  if(methods.includes('reuse')&&!load)throw Error('Use --profile with reuse');
  if(!methods.length)methods.push(...(handle?['simd']:['simdSerial','simd']));
  const adaptive=methods.some(m=>variants.includes(m))?await WebAssembly.compile(
    readFileSync(new URL('../docs/adaptive.wasm',import.meta.url))):null;
  const module=methods.some(m=>!m.startsWith('simd')&&!variants.includes(m))?await WebAssembly.compile(readFileSync(new URL('../docs/chain.wasm',import.meta.url))):null;
  const simd=methods.some(m=>m.startsWith('simd'))?await WebAssembly.compile(
    readFileSync(new URL('../docs/chain-fast.wasm',import.meta.url))):null;
  const setup=performance.now()-start;
  let expected,learned;
  for(const method of methods){
    const fast=['simd','simdSerial'].includes(method);
    const progress=step=>{
      console.error('Block',step.layer,'finished in',Math.round(step.ms),'ms');
    };
    const result=variants.includes(method)?await runAdaptive(adaptive,bank,method,progress,undefined,profile):
      await execute(fast?simd:module,bank,fast?method.replace('simd','packed'):method,progress);
    if(save&&method==='learn')learned=saveTimings(result.policy.choices,bank.ids.length,engine);
    const key=JSON.stringify(result.checkpoints.map(s=>[s.hashes,s.routes]));
    expected??=key;
    if(key!==expected)throw Error('Layer outputs differ across layouts');
    if(process.stdout.isTTY){
      console.log(handle?'Ergo':'Synthetic',method,(result.ms/1000).toFixed(2)+' s',
        result.stats.scans+' expert scans',(result.stats.wasm/1048576).toFixed(2)+' MiB Wasm');
      if(result.policy)console.log('Dense',result.policy.packed?'packed':'plain',
        '· expert queue',result.policy.queue?'on':'off','· calibration',result.policy.ms.toFixed(1)+' ms');
      if(method===methods.at(-1)&&methods.length>1)console.log('All routes and layer output bits match.');
    }else console.log(JSON.stringify({...result,method,setup,version:process.version,peakRSSKiB:process.resourceUsage().maxRSS,
      ids:bank.ids,index:bank.digest,synthetic:!handle}));
  }
  if(save)await writeFile(save,JSON.stringify(learned),{flag:'wx',mode:0o600});
}finally{await handle?.close();}
