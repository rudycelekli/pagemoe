import {range,page,probe} from './expert-source.mjs';
import {accumulate} from './expert.mjs';
import {compile,engine,pageBytes,splitPage} from './expert-compact.mjs';

const archiveHash='67ab3026c747720eadcafae566ff01fbc4d339910743b87da2e21bc440ee6bb8';
const archiveSize=20822093;
const expected={
  83:'b7f4cae1568b4b3b4b137fad9036de5900e8f53dc4a03ebc608b15aa0b1f0a15',
  117:'9e641bae9a961f0c60832e7500c12c4357c00089fddeca7b954791caa57eef13',
  221:'c821983a6f79ed3fa7ca9194d6d14186cacf69d211ff3c852c4391e7d4527240'
};
const now=()=>performance.now();
const status=value=>postMessage({status:value});
const digest=async a=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',a)),v=>v.toString(16).padStart(2,'0')).join('');
function check(b){if(!b)throw Error('The file or output does not match the verified expert.');}

async function download(){
  const ranges=await (await fetch('expert-ranges.json')).json();
  check(ranges.length===20);
  const parts=await Promise.all(ranges.slice(16).map(range));
  const raw=new Uint8Array(128*pageBytes);
  let p=0;
  for(let i=0;i<128;i++)for(const a of page(parts,i)){raw.set(a,p);p+=a.length;}
  check(p===raw.length);
  return raw;
}
async function run(file,seed){
  const start=now();
  status(file?'Checking your local file…':'Downloading four verified ranges from Hugging Face…');
  const module=await WebAssembly.compile(await (await fetch('expert-pair.wasm')).arrayBuffer());
  let raw=null,archive=null;
  if(file){
    if(file.size!==archiveSize)throw Error('Choose a saved expert 40 .pmx file.');
    archive=new Uint8Array(await file.arrayBuffer());
    check(await digest(archive)===archiveHash);
  }else raw=await download();
  const x=probe(seed);
  check(Object.hasOwn(expected,seed));
  const results={},kernels={},order=raw?['raw','compact']:['compact'];
  let saved;
  status('Building the execution layouts…');
  for(const name of order){
    const before=now();
    const layout=raw?compile(raw,name):{mode:'compact',pages:[archive],bytes:archive.length};
    const k=engine(module,layout,name==='raw'?'raw':'paired');
    results[name]={size:layout.bytes,setup:now()-before,ms:[],memory:k.memory};
    kernels[name]=k;
    if(raw&&name==='compact'){
      const chart=await (await fetch('compact-map.json')).json();
      check(await digest(raw)===chart.source&&chart.map.length===layout.pages.length);
      check(layout.pages.every((p,i)=>new DataView(p.buffer,p.byteOffset,4).getUint32(0,true)===chart.map[i]));
      saved=new Blob(layout.pages,{type:'application/octet-stream'});
      check(saved.size===archiveSize && await digest(await saved.arrayBuffer())===archiveHash);
    }
  }
  let ref;
  if(raw){
    status('Checking the original projection…');
    ref=new Float64Array(8192);
    for(let p=0;p<raw.length;p+=pageBytes)accumulate(splitPage(raw.subarray(p,p+pageBytes)),x,ref);
    check(await digest(ref)===expected[seed]);
  }
  for(let i=-1;i<6;i++){
    status(i<0?'Checking first use…':'Timing pass '+(i+1)+' of 6…');
    for(const name of i%2===0?order:[...order].reverse()){
      const t=now();
      const {read,y,active}=kernels[name].run(x);
      const ms=now()-t;
      if(i===-1)Object.assign(results[name],{first:ms,read,active});
      else results[name].ms.push(ms);
      if(ref)check(y.every((v,j)=>Object.is(v,ref[j])));
      else check(await digest(y)===expected[seed]);
    }
  }
  postMessage({results,saved,elapsed:now()-start});
}
self.onmessage=({data})=>run(data.file,data.seed).catch(e=>postMessage({error:e.message}));
