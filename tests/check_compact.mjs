import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {pageBytes,compile,engine,splitPage} from '../docs/expert-compact.mjs';
import {probe} from '../docs/expert-source.mjs';
import {accumulate} from '../docs/expert.mjs';

const module=new WebAssembly.Module(readFileSync('docs/expert-live.wasm'));
const paired=new WebAssembly.Module(readFileSync('docs/expert-pair.wasm'));
const N=8192;
// Both signed zero codes, last output only, near-zero and odd sparse counts,
// bitmap break-even, high mask bit, a fully empty page and dense tail.
const raw=new Uint8Array(3*pageBytes);
const [u,s,d,t]=splitPage(raw.subarray(0,pageBytes));
s.fill(127);t.fill(127);d.fill(0x88);
for(let j=0;j<32;j++)u[j*N/2]=2;
function put(row,i,v){
  const p=row*16+(i>>1),shift=4*(i%2);
  d[p]=(d[p]&~(15<<shift))|(v<<shift);
}
put(N-1,31,1);
put(0,0,10);
put(1,0,14);
put(2,0,15);
for(let i=0;i<6142;i++)put(i,8,2);
for(let i=0;i<6143;i++)put(i,12,3);
for(let i=0;i<N;i++)put(i,13,11);
const [a,b,c,z]=splitPage(raw.subarray(2*pageBytes));
let seed=86;
for(const v of [a,c])for(let j=0;j<v.length;j++){
  seed=(Math.imul(seed,1664525)+1013904223)>>>0;v[j]=seed>>>24;
}
b.fill(120);z.fill(117);
for(const [wasm,modes] of [[module,['raw','column','prune','compact']],[paired,['raw','rawLate','compact','late','paired']]]){
  for(const mode of modes){
    const format=mode==='rawLate'?'raw':['late','paired'].includes(mode)?'compact':mode;
    const layout=compile(raw,format),kernel=engine(wasm,layout,mode);
    if(mode==='compact'){
      assert.equal(layout.removed,59);
      assert.equal(layout.sparse,3);
      assert.equal(layout.pages[1].length,4);
      assert.equal(layout.pages[0][3],128);
    }
    for(const x of [new Float32Array(N).fill(1),new Float32Array(N),probe(1),probe(37),probe(189)]){
      const ref=new Float64Array(N);
      for(let i=0;i<3;i++)accumulate(splitPage(raw.subarray(i*pageBytes,(i+1)*pageBytes)),x,ref);
      const result=kernel.run(x);
      assert.ok(result.read<=layout.bytes);
      assert.deepEqual(new Uint8Array(result.y.buffer),new Uint8Array(ref.buffer));
    }
    assert.throws(()=>kernel.run(probe(7).fill(NaN)));
    assert.throws(()=>kernel.run(new Float32Array(32)));
  }
}
assert.throws(()=>engine(paired,compile(raw,'raw'),'paired'));
assert.throws(()=>compile(raw.subarray(1),'raw'));
assert.throws(()=>compile(raw,'unknown'));
t[0]=255;
assert.throws(()=>compile(raw,'compact'));

// Cover extreme valid scales and the smallest/largest finite FP32 inputs.
t.fill(254);
for(const scale of [0,254]){
  s.fill(scale);t.fill(scale);
  for(const v of [2**-149, (2-2**-23)*2**127]){
    const x=new Float32Array(N).fill(v),ref=new Float64Array(N);
    const page=raw.subarray(0,pageBytes);
    accumulate(splitPage(page),x,ref);
    for(const mode of ['rawLate','late','paired']){
      const k=engine(paired,compile(page,mode==='rawLate'?'raw':'compact'),mode);
      assert.deepEqual(k.run(x).y,ref);
    }
  }
}
