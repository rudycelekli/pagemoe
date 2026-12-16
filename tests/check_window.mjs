import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {allocate,MiB,plan,sha} from '../docs/window-core.mjs';
import {choose,candidates,options} from '../docs/window-policy.mjs';
import {accumulate} from '../docs/expert.mjs';
import {compile,pageBytes,splitPage} from '../docs/expert-compact.mjs';
import {probe} from '../docs/expert-source.mjs';

const module=new WebAssembly.Module(readFileSync('docs/expert-window.wasm'));
const info=JSON.parse(readFileSync('docs/window-manifest.json'));
assert.equal(info.source,JSON.parse(readFileSync('docs/compact-map.json')).source);
const meta=info.manifest;
for(let mb=3;mb<=24;mb++){
  const limit=mb*MiB;
  for(const name of candidates(meta,limit)){
    const o=options(name,limit);
    assert.ok(allocate(module,meta,o.limit,o.mode,o.serial,o.progressive).memory<=limit);
  }
}
// The first implementation grew to 16.125 MiB for 14 raw slots.
const rawManifest={size:128*pageBytes,hash:meta.hash,
  blocks:meta.blocks.map(({hash},i)=>({hash,size:4*pageBytes,at:4*i*pageBytes}))};
const stress=allocate(module,rawManifest,16*MiB,2);
assert.equal(stress.kept,12*4*pageBytes);
assert.ok(stress.memory<=16*MiB);
assert.throws(()=>plan(meta,2*MiB));
assert.throws(()=>plan({...meta,size:0},3*MiB));
assert.throws(()=>plan({...meta,blocks:meta.blocks.slice(1)},3*MiB));
assert.throws(()=>plan({...meta,blocks:meta.blocks.slice().reverse()},3*MiB));

const records=(first,total)=>[1,2].map(()=>({first,total,memory:2*MiB,limit:3*MiB}));
const profile={serial:records(40,120),overlap:records(42,109)};
assert.equal(choose(meta,3*MiB,profile,1).name,'serial');
assert.equal(choose(meta,3*MiB,profile,3).name,'overlap');
assert.throws(()=>choose(meta,4*MiB,profile,3));
profile.overlap=records(39,117);
assert.equal(choose(meta,3*MiB,profile,1).name,'serial');
profile.overlap[0].first=NaN;
assert.throws(()=>choose(meta,3*MiB,profile,1));

// A real arithmetic fixture containing signed zero, sparse and dense columns.
// Vary the block sizes and put a nonzero at the very end of the file.
const raw=new Uint8Array(128*pageBytes),xs=[probe(31),probe(75)];
const refs=xs.map(()=>new Float64Array(8192));
for(let i=0;i<128;i++){
  const parts=splitPage(raw.subarray(i*pageBytes,(i+1)*pageBytes)),[u,s,d,t]=parts;
  s.fill(121);t.fill(124);u.fill(0x53);
  if(i%2)d.fill(0x88);
  else d.fill(0x17);
  if(i>3)d[d.length-1]=0x81;
  xs.forEach((x,j)=>accumulate(parts,x,refs[j]));
}
const pages=compile(raw,'compact').pages;
const packed=Buffer.concat(pages);
const manifest={size:packed.length,hash:await sha(packed),blocks:[]};
let at=0;
for(let i=0;i<pages.length;i+=4){
  const block=Buffer.concat(pages.slice(i,i+4));
  manifest.blocks.push({at,size:block.length,hash:await sha(block)});
  at+=block.length;
}
const file={getSize:()=>packed.length,read(dest,{at}){
  dest.set(packed.subarray(at,at+dest.length));return dest.length;
}};
for(const mb of [3,8,40]){
  const limit=mb*MiB;
  for(const name of candidates(manifest,limit)){
    const o=options(name,limit);
    const k=allocate(module,manifest,o.limit,4,o.serial,o.progressive);
    for(const j of [0,1,0]){
      const r=await k.project(file,xs[j]);
      assert.deepEqual(r.y,refs[j]);
    }
    assert.equal((await k.project(file,xs[1])).bytes,packed.length-k.kept);
  }
}
const bad=allocate(module,manifest,3*MiB,4);
await assert.rejects(bad.project({...file,read:()=>0},xs[0]),/Short read/);
await assert.rejects(bad.project({...file,getSize:()=>1},xs[0]),/size changed/);
packed[packed.length-1]^=1;
await assert.rejects(bad.project(file,xs[0]),/SHA-256/);

assert.equal(choose(meta,24*MiB,null,1).name,'small');
assert.equal(choose(meta,24*MiB,null,3).name,'progressive');
assert.equal(choose(meta,16*MiB,null,3).name,'overlap');
assert.equal(options('small',16*MiB).limit,3*MiB);
