import assert from 'node:assert/strict';
import fs from 'node:fs';
import {controller,decide} from '../docs/controller.mjs';
import {attend} from '../docs/chain-math.mjs';

assert.equal(decide([[1,9],[3,3],[2,2.04]]).save,true);
assert.equal(decide([[1,1.05],[1,1.1],[1,.1]]).save,false);
for(const bad of [[],[[1,0],[1,2],[1,2]],[[1,1],[1,NaN],[1,1]]])assert.throws(()=>decide(bad));
const c=controller();
await assert.rejects(c.select('queue',async (_,arm)=>new Float64Array([arm?-0:0])),/differ/);
assert.deepEqual(c.trained,[]);
const calls=[];
await c.select('queue',async (i,k)=>{calls.push([i,k]);return new Float64Array([i]);});
assert.deepEqual(calls,[[0,false],[0,true],[1,true],[1,false],[2,false],[2,true]]);
assert.equal(await controller(c.choices).select('queue',()=>assert.fail()),c.choices.queue.save);
const {instance:{exports:w}}=await WebAssembly.instantiate(fs.readFileSync(new URL('../docs/adaptive.wasm',import.meta.url)));
w.clear_lanes();w.prepare_windows(2097152);
const p=Array.from({length:4},()=>w.reserve_window(524288));
for(const slot of [0,2])for(const [r,cols] of [[32,8192],[8,32768]]){
  const words=new Uint16Array(w.memory.buffer,p[slot],r*cols);
  const x=new Float32Array(w.memory.buffer,p[1],cols*4);
  for(let i=0;i<words.length;i++)words[i]=((i%9+112)<<7)|(i&0x807f);
  for(let i=0;i<x.length;i++)x[i]=Math.sin(i);
  const y=new Float64Array(w.memory.buffer,w.output(),r*4);
  w.matrix(slot,1,r,cols,4);
  const base=y.slice();
  w.matrix_four(slot,r,cols);
  assert.deepEqual(base,y);
}
assert.ok(w.memory.buffer.byteLength<=3*1048576);
const qkv=[0,1].map(i=>{
  const x=new Float32Array(10240);
  x[0]=1;x[8192]=1;x[9216]=i;
  return x;
});
const scale=new Float32Array(128).fill(1);
assert.equal(attend(qkv,scale,scale,true)[1][0],.5);
assert.ok(attend(qkv,scale,scale,false)[1][0]>.9);
console.log('Adaptive controller, global attention and four-position kernel passed');

const {saveTimings,loadTimings}=await import('../docs/device-timing.mjs');
const saved=saveTimings({queue:{pairs:[[1,1],[1,2],[1,3]]},dense:{pairs:[[8,2],[3,1],[5,2]]}},4,'test');
assert.equal(loadTimings(saved,4,'test').queue.save,false);
assert.equal(loadTimings(saved,4,'test').dense.save,true);
assert.throws(()=>loadTimings(saved,3,'test'));
assert.throws(()=>loadTimings(saved,4,'other'));
assert.throws(()=>loadTimings({...saved,dense:[[2,1]]},4,'test'));
const {openBank}=await import('../docs/chain.mjs');
const {sha}=await import('../docs/window-core.mjs');
async function make(groups){
  const b=new Uint8Array([10,11]),table=Array.from({length:15},(_,i)=>i);
  const data=new TextEncoder().encode(JSON.stringify({ids:[1],revision:'6c3135eb42c8ef2ae46eb693e1a503f57432ff26',
    palettes:{1:table,2:table},files:{a:[[0,1,await sha(b.slice(0,1)),0],[1,1,await sha(b.slice(1)),0]]},groups}));
  return new Blob([b,data,Buffer.from(await sha(data),'hex'),new Uint32Array([data.length]),'PMCHAIN1']);
}
const groupHash=await sha(new Uint8Array([10,11]));
assert.equal((await openBank(await make({0:[2,2,groupHash]}))).runs.size,1);
for(const groups of [{0:[2,3,groupHash]},{0:[3,2,groupHash]},{0:[2,2,groupHash],1:[2,2,groupHash]}])
  await assert.rejects(openBank(await make(groups)));
