import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {queued} from '../docs/fleet-queue.mjs';
import {bank,History,methods,tasks} from '../docs/fleet-core.mjs';
import {MiB,sha} from '../docs/window-core.mjs';
import {compile,pageBytes,splitPage} from '../docs/expert-compact.mjs';
import {accumulate} from '../docs/expert.mjs';
import {probe} from '../docs/expert-source.mjs';

const module=new WebAssembly.Module(readFileSync('docs/expert-fleet.wasm'));
const entries=new Map(),data=new Map();
for(const id of [2,5,9]){
  const raw=new Uint8Array(5*pageBytes);
  for(let j=0;j<5;j++){
    const [u,s,d,t]=splitPage(raw.subarray(j*pageBytes,(j+1)*pageBytes));
    u.fill(0x72);s.fill(120+j);t.fill(121);
    for(let k=0;k<8192;k++)d[16*k]=1+(k*id+j)%6;
    if(j===4)d[d.length-1]=0x70;
  }
  const {pages}=compile(raw,'compact');
  const scale=Float32Array.from({length:8192},(_,i)=>.25+(i+id)%5/16);
  pages.push(new Uint8Array(scale.buffer));
  const bytes=Buffer.concat(pages),blocks=[];
  let at=0;
  for(const p of pages){
    blocks.push({at,size:p.length,weights:p===pages.at(-1)?0:p.length,hash:await sha(p)});
    at+=p.length;
  }
  const file={getSize:()=>bytes.length,read(dst,{at}){
    dst.set(bytes.subarray(at,at+dst.length));return dst.length;
  }};
  entries.set(id,{id,file,blocks,size:bytes.length});
  data.set(id,{raw,bytes,scale});
}
const requests=Array.from({length:10},(_,i)=>({
  ids:i===4||i===5?[9,5]:[5,2],p:[.3,.7],x:probe(47+i)
}));
const expected=requests.map(r=>{
  const answer=new Float64Array(8192);
  for(const id of r.ids.slice().sort((a,b)=>a-b)){
    const {raw,scale}=data.get(id),out=new Float64Array(8192);
    for(let p=0;p<raw.length;p+=pageBytes)accumulate(splitPage(raw.subarray(p,p+pageBytes)),r.x,out);
    const rms=Math.sqrt(out.reduce((s,v)=>s+v*v,0)/8192+1e-12);
    for(let j=0;j<out.length;j++)answer[j]+=out[j]/rms*scale[j]*r.p[r.ids.indexOf(id)];
  }
  return answer;
});
assert.ok(expected.some(arr=>arr.some(v=>v!==0)));
assert.throws(()=>tasks([{...requests[0],ids:[9,9]}]));
assert.throws(()=>bank(module,entries,2*MiB,'predict'));
for(const method of methods){
  const runner=bank(module,entries,3*MiB,method);
  const stride=['online','token'].includes(method)?1:4;
  let result;
  for(let i=0;i<requests.length;i+=stride){
    result=await runner.run(requests.slice(i,i+stride),i+stride<requests.length);
    assert.deepEqual(result.ys,expected.slice(i,i+stride));
    assert.ok(result.stats.memory<=3*MiB);
  }
  const {stats:s}=result;
  assert.equal(s.projections,20);
  assert.equal(s.scans,stride===1?20:7);
  assert.equal(s.guesses>0,['predict','online'].includes(method));
  if(method==='online')assert.ok(s.wasted>0);
  assert.ok(s.useful<=s.guesses);
}
for(const guided of [false,true]){
  const newBank=()=>bank(module,entries,3*MiB,guided?'predict':'group');
  const all=await queued(newBank(),requests,guided);
  assert.deepEqual(all.ys,expected);
  assert.equal(all.stats.scans,6);
  assert.equal(all.stats.projections,20);
  const eager=newBank();
  const first=await queued(eager,requests.slice(0,1),guided);
  const rest=await queued(eager,requests.slice(1),guided);
  assert.deepEqual([...first.ys,...rest.ys],expected);
  assert.equal(rest.stats.projections,20);
  await assert.rejects(queued(eager,Array(25).fill(requests[0]),guided));
}
const history=new History();
history.see([9,2]);history.see([2,5]);
assert.equal(history.forecast(),2);
history.see([9]);history.see([9]);
assert.equal(history.forecast(),9);
const failed=bank(module,entries,3*MiB,'predict');
data.get(2).bytes[0]^=1;
await assert.rejects(failed.run(requests.slice(0,1),true),/integrity/);
data.get(2).bytes[0]^=1;
await assert.rejects(failed.run(requests.slice(0,1),false),/reused/);
const badRead=bank(module,entries,3*MiB,'group');
entries.get(2).file.read=()=>0;
await assert.rejects(badRead.run(requests.slice(0,1),false),/Short expert/);
