const assert = require('node:assert/strict');
const wasm = require('node:fs').readFileSync('docs/codec.wasm');
const make = () => new WebAssembly.Instance(new WebAssembly.Module(wasm)).exports;
const w = make(), p = w.init(1024);
const x = new Float32Array(w.memory.buffer,w.input(),128);
const y = new Float32Array(w.memory.buffer,w.output(),128);
const data = new Uint8Array(w.memory.buffer,p,1024);
for (const b of [2,3,4]) for (const mode of [0,1]) {
  const stride=8*b+2;
  data.fill(255);
  for(let i=0;i<128;i++)x[i]=Math.sin(i*1.3)*((i>>3)%2?.08:.2);
  const orig=x.slice();
  w.pack(1,128,b,mode);
  assert.equal(data[0],255);
  assert.equal(data[1+2*stride],255);
  w.apply(1,128,0,b,mode);
  const decoded=y.slice();
  for(let i=0;i<128;i++){
    const start=1+(i>>6)*stride,g=(i>>3)&7;
    const tick=mode?data[start]-9*((data[start+1]>>g)&1):data[start+(g>>2)];
    let code=0;
    for(let bit=0;bit<b;bit++){
      const k=bit+(i%64)*b;
      code+=((data[start+2+(k>>3)]>>(k%8))&1)<<bit;
    }
    const value=(code-((1<<b)-1)/2)*2**((tick-192)/12);
    assert.ok(Math.abs(value-decoded[i])<1e-6);
    assert.ok(Math.abs(value-orig[i])<.1);
  }
  x.fill(.25);
  w.apply(1,64,2,b,mode);
  for(let i=0;i<2;i++)assert.ok(Math.abs(y[i]-decoded.slice(64*i,64*(i+1)).reduce((a,v)=>a+v*.25,0))<1e-5);
}
// Original MLX affine layout, including a half subnormal.
data.set([1,0,0,188,...Array(64).fill(128)]);
w.apply(0,64,0,8,0);
assert.equal(y[0],128*2**-24-1);
for (const args of [[0,63,2,0],[0,64,5,0],[2,64,3,1],[0,64,2,2]]) {
  const bad=make(); bad.init(18);
  assert.throws(()=>bad.pack(...args),WebAssembly.RuntimeError);
}
