import {compile,engine,pageBytes,splitPage} from './expert-compact.mjs';
import {accumulate} from './expert.mjs';
const wasm=await WebAssembly.compile(await (await fetch('expert-pair.wasm')).arrayBuffer());
const modes=['raw','rawLate','compact','late','paired'];
const count=modes.length;
const now=()=>performance.now();
function check(ok){if(!ok)throw Error('Invalid projection or parity mismatch');}
async function digest(bytes){
  const h=await crypto.subtle.digest('SHA-256',bytes);
  return Array.from(new Uint8Array(h),v=>v.toString(16).padStart(2,'0')).join('');
}

export async function measure({probes,ordinal},raw){
  check(raw.length===128*pageBytes);
  const kernels={},build={},trials=[];
  // Rotate preparation order across experts as well as request order within.
  for(let k=0;k<count;k++){
    const mode=modes[(k+ordinal)%count],start=now();
    const layout=compile(raw,mode.startsWith("raw")?"raw":"compact");
    kernels[mode]=engine(wasm,layout,mode);
    build[mode]={ms:now()-start,bytes:layout.bytes,memory:kernels[mode].memory,
      removed:layout.removed,sparse:layout.sparse};
  }
  for(const {x,expected,scenario} of probes){
    const input=Float32Array.from(x),ref=new Float64Array(8192);
    const start=now();
    for(let p=0;p<raw.length;p+=pageBytes)accumulate(splitPage(raw.subarray(p,p+pageBytes)),input,ref);
    const jsMs=now()-start;
    let diff=0,energy=0;
    for(let j=0;j<8192;j++){diff+=(ref[j]-expected[j])**2;energy+=expected[j]**2;}
    check(diff/energy<=1e-7);
    const result={};
    for(let lap=-1;lap<count;lap++){
      for(let k=0;k<count;k++){
        const mode=modes[(count+ordinal+lap+k)%count];
        const begin=now();
        const {read,active,y}=kernels[mode].run(input);
        const t=now()-begin;
        check(t>0&&ref.every((v,j)=>Number.isFinite(v)&&Object.is(v,y[j])));
        if(lap<0)result[mode]={read,active,first:t,ms:[]};
        else{
          check(result[mode].read===read&&result[mode].active===active);
          result[mode].ms.push(t);
        }
      }
    }
    trials.push({scenario,jsMs,result,nmse:diff/energy,output:await digest(ref)});
  }
  return {hash:await digest(raw),build,trials};
}
