// Read one finite, little-endian f32 tile. Return measurements only.
const fs = require('node:fs');
const {createHash} = require('node:crypto');
const bytes = fs.readFileSync(0);
const wasm = fs.readFileSync('docs/codec.wasm');
const w = new WebAssembly.Instance(new WebAssembly.Module(wasm)).exports;
if (!bytes.length || bytes.length % 256 || bytes.length > (8<<20)) throw Error('bad tile');
const data = new Float32Array(Uint8Array.from(bytes).buffer);
const pos = w.init(data.length);
const x = new Float32Array(w.memory.buffer,w.input(),65536);
const y = new Float32Array(w.memory.buffer,w.output(),65536);
let energy=0;
for(const v of data) energy+=v*v;
if(!Number.isFinite(energy)||!energy)throw Error('bad energy');
function measure(bits,mode){
  let error=0, offset=0;
  for(let start=0;start<data.length;start+=x.length){
    const block=data.subarray(start,start+x.length);
    x.set(block);
    w.pack(offset,block.length,bits,mode);
    w.apply(offset,block.length,0,bits,mode);
    for(let i=0;i<block.length;i++)error+=(block[i]-y[i])**2;
    offset+=block.length/64*(2+8*bits);
  }
  if(!Number.isFinite(error))throw Error('bad reconstruction');
  return {bytes:offset,nmse:error/energy,
    sha256:createHash('sha256').update(new Uint8Array(w.memory.buffer,pos,offset)).digest('hex')};
}
console.log(JSON.stringify([2,3,4].map(bits=>({bits,pair:measure(bits,0),switch:measure(bits,1)}))));
