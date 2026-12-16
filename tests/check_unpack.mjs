// The complete BF16 word space plus a highly skewed distribution.
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';
for(const binary of ['chain','chain-fast']){
  const {instance:{exports:w}}=await WebAssembly.instantiate(readFileSync(new URL('../docs/'+binary+'.wasm',import.meta.url)));
  w.clear_lanes();w.prepare_windows(4*524288);
  const slots=Array.from({length:4},()=>w.reserve_window(524288));
  assert.ok(w.memory.buffer.byteLength<=3*1048576);
  const src=new Uint8Array(w.memory.buffer,slots[0],524288);
  const n=65536;
  const dst=new Uint16Array(w.memory.buffer,slots[2],n);
  for(const skew of [false,true]){
    const words=Uint16Array.from({length:n},(_,i)=>skew?(i%129===0?i:((112+i%15)<<7)|(i&0x807f)):i);
    src.fill(0);src.set(Array.from({length:15},(_,i)=>112+i));
    let pos=15+n*1.5;
    for(const [i,v] of words.entries()){
      const exp=(v>>7)&255,code=exp>=112&&exp<127?exp-112:15;
      src[15+i]=(v&127)|((v>>8)&128);
      src[15+n+(i>>1)]|=code<<(4*(i&1));
      if(code===15)src[pos++]=exp;
    }
    w.expand_bf16(n,pos);
    assert.deepEqual(dst,words);
    // A panic traps the entire Wasm instance. Always discard it.
    for(const delta of [-1,1]){
      const {instance:{exports:bad}}=await WebAssembly.instantiate(readFileSync(new URL('../docs/'+binary+'.wasm',import.meta.url)));
      bad.clear_lanes();bad.prepare_windows(4*524288);
      const buffer=Array.from({length:4},()=>bad.reserve_window(524288));
      new Uint8Array(bad.memory.buffer,buffer[0],524288).set(src);
      assert.throws(()=>bad.expand_bf16(n,pos+delta),WebAssembly.RuntimeError);
    }
  }
}
console.log('Both decoders restored all 65,536 BF16 words and rejected malformed escapes');
