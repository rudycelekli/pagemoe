import {accumulate,compress,distribution,quantize,restore,table,unpackPage} from './expert.mjs';

const now=()=>performance.now();
function equal(x,y){
  if(x.length!==y.length)throw Error('Exact length mismatch');
  for(let i=0;i<x.length;i++)if(x[i]!==y[i])throw Error('Exact byte mismatch');
}
function digest(a){
  return crypto.subtle.digest('SHA-256',a).then(b=>Array.from(new Uint8Array(b),v=>v.toString(16).padStart(2,'0')).join(''));
}
function pagesOf(bytes,n){
  const pages=[];
  for(let p=0;p<bytes.length;){
    pages.push([16*n,n,16*n,n].map(size=>{
      p+=size;return bytes.subarray(p-size,p);
    }));
  }
  return pages;
}
function entropy(counts){return counts.map(c=>table(distribution(c)));}
function error(x,y){
  let xx=0,xy=0,yy=0,d=0;
  for(let j=0;j<x.length;j++){
    xx+=x[j]*x[j];yy+=y[j]*y[j];xy+=x[j]*y[j];d+=(x[j]-y[j])**2;
  }
  if(!(xx>0&&yy>0&&Number.isFinite(d)))throw Error('Degenerate expert');
  return {nmse:d/xx,cosine:xy/Math.sqrt(xx*yy)};
}
function run(pages,x,unpack){
  const y=new Float64Array(x.length);
  const start=now();
  let active=0;
  for(const page of pages){
    const h=accumulate(unpack(page),x,y);
    for(const a of h)active+=a>0;
  }
  return {y,active,ms:now()-start};
}
export async function measure(config,raw){
  const {width:n,groups,training,books,plans,local}=config;
  if(raw.length!==n*34*groups)throw Error('Unexpected payload size');
  const source=pagesOf(raw,n),shared=entropy(training),privateTables=entropy(local);
  const hash=await digest(raw);
  const exact=[],arms={};
  function size(pages){return pages.reduce((a,b)=>a+b.byteLength,0);}
  let localBytes=0;
  for(const page of source){
    const packed=compress(page,shared);
    restore(packed,shared,n).forEach((v,i)=>equal(v,page[i]));
    exact.push(packed);
    const other=compress(page,privateTables);
    restore(other,privateTables,n).forEach((v,i)=>equal(v,page[i]));
    localBytes+=other.length;
  }
  for(const [name,plan] of Object.entries(plans)){
    const pages=source.map((p,i)=>quantize(p,books,...plan[i]));
    arms[name]={pages,bytes:size(pages)};
  }
  const results=[];
  for(const {x,expected,scenario} of config.probes){
    const input=Float32Array.from(x);
    const reference=run(source,input,p=>p);
    const cpu=error(expected,reference.y);
    if(cpu.nmse>1e-7)throw Error('Browser disagrees with NumPy '+cpu.nmse);
    const lossless=run(exact,input,p=>restore(p,shared,n));
    equal(new Uint8Array(reference.y.buffer),new Uint8Array(lossless.y.buffer));
    const row={scenario,cpu,vectors:{raw:Array.from(reference.y)},active:reference.active,rawMs:reference.ms,exactMs:lossless.ms,arms:{}};
    for(const [name,arm] of Object.entries(arms)){
      const trial=run(arm.pages,input,p=>unpackPage(p,books,n));
      row.vectors[name]=Array.from(trial.y);
      row.arms[name]={...error(reference.y,trial.y),ms:trial.ms,active:trial.active,bytes:arm.bytes};
    }
    results.push(row);
  }
  return {hash,rawBytes:raw.length,exactBytes:size(exact),localBytes,results};
}
