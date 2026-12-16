import {accumulate,distribution,table} from './expert.mjs';
import {indexPage,select} from './expert-select.mjs';

export async function measure({training,probes},raw){
  const tables=training.map((h,i)=>i%2?table(distribution(h)):h.map(c=>table(distribution(c)))),n=8192;
  if(raw.length!==128*n*34)throw Error('Bad input size');
  const pages=[],compressed=[];
  for(let p=0;p<raw.length;){
    const parts=[16*n,n,16*n,n].map(size=>{
      p+=size;
      return raw.subarray(p-size,p);
    });
    pages.push(parts);
    compressed.push(indexPage(parts,tables));
  }
  const results=[];
  for(const {x,expected,scenario} of probes){
    const input=Float32Array.from(x),y=new Float64Array(n),ref=new Float64Array(n);
    const before=performance.now();
    for(const p of pages)accumulate(p,input,ref);
    const start=performance.now();
    // 128 page ends, fixed-width uint32 offsets.
    const masks=[];
    let read=512,rawRead=0,pairs=0,active=0;
    for(const p of compressed){
      const r=select(p,tables,input,y);
      masks.push(r.mask);
      read+=r.read;rawRead+=r.raw;pairs+=r.pairs;active+=r.active;
    }
    const ms=performance.now()-start;
    let signal=0,diff=0;
    for(let j=0;j<n;j++){
      if(!Number.isFinite(y[j])||!Object.is(y[j],ref[j]))throw Error('Output mismatch');
      signal+=expected[j]**2;diff+=(expected[j]-y[j])**2;
    }
    if(!(diff/signal<=1e-7))throw Error('Reference mismatch');
    results.push({scenario,masks,read,rawRead,pairs,active,ms,rawMs:start-before,nmse:diff/signal});
  }
  const hash=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',raw)),v=>v.toString(16).padStart(2,'0')).join('');
  return {hash,rawBytes:raw.length,stored:compressed.reduce((a,b)=>a+b.length,512),results};
}
