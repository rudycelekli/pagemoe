import {install,measure,MiB,sha,verify} from './window-store.mjs';
import {pageBytes,splitPage} from './expert-compact.mjs';
import {accumulate} from './expert.mjs';

const arms={
  raw:{mode:0,limit:40*MiB},
  rawLate:{mode:2,limit:40*MiB},
  rawSmall:{mode:2,limit:3*MiB},
  paired:{mode:4,limit:40*MiB},
  progressive:{mode:4,limit:40*MiB,progressive:true},
  serial:{mode:4,limit:3*MiB,serial:true},
  windowed:{mode:4,limit:3*MiB},
  hybrid:{mode:4,limit:16*MiB}
};
export async function bench(file,inputs,ordinal,repeats){
  const opfs=await navigator.storage.getDirectory();
  const name='test-'+crypto.randomUUID(),dir=await opfs.getDirectoryHandle(name,{create:true});
  try{
    const raw=new Uint8Array(await file.arrayBuffer());
    const xs=inputs.map(x=>Float32Array.from(x));
    const refs=xs.map(x=>{
      const y=new Float64Array(8192);
      for(let i=0;i<raw.length;i+=pageBytes)accumulate(splitPage(raw.subarray(i,i+pageBytes)),x,y);
      verify(y.every(Number.isFinite));
      return y;
    });
    const entries={},build={},trials=[];
    const order=ordinal%2?['compact','raw']:['raw','compact'];
    for(const format of order){
      const e=entries[format]=await install(dir,raw,format);
      const {size,hash}=e.manifest;
      build[format]={size,hash,install:e.install,convert:e.convert};
    }
    const keys=Object.keys(arms);
    for(let r=0;r<repeats;r++){
      const results={};
      for(let j=0;j<keys.length;j++){
        const key=keys[(ordinal+(r%2?keys.length-1-j:j))%keys.length],arm=arms[key];
        const {outputs,...result}=await measure(entries[arm.mode===4?'compact':'raw'],xs,arm);
        verify(outputs.every((y,i)=>y.length===8192&&y.every((v,k)=>Object.is(v,refs[i][k]))));
        results[key]=result;
      }
      trials.push(results);
    }
    return {trials,build,inputs:await Promise.all(xs.map(sha)),outputs:await Promise.all(refs.map(sha))};
  }finally{await opfs.removeEntry(name,{recursive:true});}
}
