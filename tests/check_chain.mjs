import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {openBank,expandPage,execute} from '../docs/chain.mjs';
import {attend,route} from '../docs/chain-math.mjs';
import {sha} from '../docs/window-core.mjs';

const module=await WebAssembly.compile(readFileSync(new URL('../docs/chain.wasm',import.meta.url)));
const w=new WebAssembly.Instance(module).exports;
w.clear_lanes();w.prepare_windows(2097152);
const ptr=Array.from({length:4},()=>w.reserve_window(524288));
assert.ok(w.memory.buffer.byteLength<=3*1048576);
assert.throws(()=>w.memory.grow(8));
const s=new Uint8Array(w.memory.buffer,ptr[0],524288);
s.fill(127,0,15);
s.set([0,128,0,0,0,0xf0,128],15);
w.expand_bf16(4,22);
assert.deepEqual([...new Uint16Array(w.memory.buffer,ptr[2],4)],[0x3f80,0xbf80,0x3f80,0x4000]);
for(let lanes=1;lanes<=4;lanes++)for(const k of [1,3]){
  const values=new Float32Array(w.memory.buffer,ptr[k],2*lanes);
  values.set(Array.from(values.keys()));
  w.matrix(2,k,2,2,lanes);
  assert.deepEqual([...new Float64Array(w.memory.buffer,w.output(),2*lanes)],
    Array(lanes).fill(-lanes).concat(Array.from({length:lanes},(_,i)=>i*3+2*lanes)));
}
const page=new Uint8Array(6+4096+4224+1+4096);
page[0]=1;page[5]=16;page[4102]=0xf0;page[4102+4224]=94;
const p=Array.from({length:15},(_,i)=>i+100);
assert.equal(expandPage(page,s,p),6+4096+8448+4096);
assert.deepEqual([...s.slice(4102,4104)],[100,94]);
assert.throws(()=>expandPage(page.slice(0,-1),s,p));
assert.deepEqual(route(new Float32Array(256),new Float32Array(256)).ids,[0,1,2,3,4,5,6,7]);
const rows=[1,2].map(v=>{const x=new Float32Array(10240);x.fill(v,9216);return x;});
const scale=new Float32Array(128).fill(1);
assert.deepEqual(attend(rows,scale,scale).map(v=>v[0]),[1,1.5]);
const emb=new Uint8Array(32768);
async function make(at=0){
  const meta=new TextEncoder().encode(JSON.stringify({ids:[2],revision:'6c3135eb42c8ef2ae46eb693e1a503f57432ff26',
    palettes:{1:p,2:p},files:{emb:[[at,emb.length,await sha(emb),0]]}}));
  return new Blob([emb,meta,Buffer.from(await sha(meta),'hex'),new Uint32Array([meta.length]),'PMCHAIN1']);
}
const file=await make();
await assert.rejects(openBank(await make(1)));
await assert.rejects(openBank(file.slice(0,-1)));
await assert.rejects(openBank(new Blob(['a'])));
await assert.rejects(execute(module,await openBank(file)),/Missing/);
const broken=new Blob(['x',file.slice(1)]);
await assert.rejects(execute(module,await openBank(broken)),/digest/);
console.log('Chain kernel, scale escapes, routes, causal attention and corrupt bank checks passed');
