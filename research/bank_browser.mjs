import {accumulate} from './expert.mjs';
import {trainer,restore,indexPage,select} from './expert-bank.mjs';

const fit=trainer(),n=8192;
let bank;
export async function measure({training,probes},raw){
  if(raw.length!==128*n*34)throw Error('Bad input size');
  const pages=[],compressed=[];
  if(!training&&!bank)bank=fit.finish();
  for(let p=0;p<raw.length;){
    const parts=[16*n,n,16*n,n].map(size=>{
      p+=size;
      return raw.subarray(p-size,p);
    });
    if(training){
      if(bank)throw Error('Training after evaluation');
      fit.observe(...parts);
      continue;
    }
    const data=indexPage(parts,bank);
    restore(data,n,bank).forEach((a,j)=>{
      for(let k=0;k<a.length;k++)if(a[k]!==parts[j][k])throw Error('Archive mismatch');
    });
    pages.push(parts);compressed.push(data);
  }
  const results=[];
  for(const {x,expected,scenario} of probes){
    const input=Float32Array.from(x),y=new Float64Array(n),ref=new Float64Array(n);
    const before=performance.now();
    for(const p of pages)accumulate(p,input,ref);
    const start=performance.now(),masks=[];
    let read=512,rawRead=0,pairs=0,active=0;
    for(const p of compressed){
      const r=select(p,bank,input,y);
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
