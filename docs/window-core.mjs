// The caller supplies trusted manifests produced from a verified source.
// A window covers four original groups, preserving their reduction order.
export const MiB=1048576;
const overhead=786432;
const maxWindow=4*(278528+68);
export const sha=async bytes=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),
  b=>b.toString(16).padStart(2,'0')).join('');
export function verify(ok,reason='Expert verification failed'){
  if(!ok)throw Error(reason);
}
export function plan(manifest,limit,serial=false,progressive=false){
  const {size,blocks,hash}=manifest;
  const valid=h=>typeof h==='string'&&/^[0-9a-f]{64}$/.test(h);
  verify(Number.isSafeInteger(limit)&&limit>=3*MiB&&valid(hash)&&blocks.length===32);
  let at=0;
  for(const block of blocks){
    verify(block.at===at&&Number.isInteger(block.size)&&block.size>=16&&block.size<=maxWindow&&valid(block.hash));
    at+=block.size;
  }
  verify(at===size);
  const room=limit-overhead;
  if(size<=room&&progressive)return {
    reads:blocks.map((b,i)=>({...b,slot:i})), slots:blocks.map(b=>b.size),pinned:blocks.length,kept:size
  };
  if(size<=room)return {reads:[{at:0,size,hash}],slots:[size],pinned:1,kept:size};
  // Leave two slots free to overlap verification and execution. Spend the
  // remaining bytes on a persistent prefix with no reordering or extra reads.
  const width=Math.max(...blocks.map(b=>b.size));
  let kept=0,pinned=0;
  while(kept+blocks[pinned].size+2*width<=room)kept+=blocks[pinned++].size;
  const slots=blocks.slice(0,pinned).map(b=>b.size);
  slots.push(width);
  if(!serial)slots.push(width);
  const reads=blocks.map((b,i)=>({...b,slot:i<pinned?i:pinned+(i-pinned)%(serial?1:2)}));
  return {reads,slots,kept,pinned};
}

export function allocate(module,manifest,limit,mode,serial=false,progressive=false){
  verify([0,2,4].includes(mode));
  const {reads,slots,kept,pinned}=plan(manifest,limit,serial,progressive);
  const w=new WebAssembly.Instance(module).exports;
  w.begin_expert();
  w.prepare_windows(slots.reduce((sum,n)=>sum+n,0));
  const offsets=slots.map(n=>w.reserve_window(n));
  const memory=w.memory.buffer.byteLength;
  verify(memory<=limit,'Window exceeds the Wasm budget');
  const input=new Float32Array(w.memory.buffer,w.input(),8192);
  const output=new Float64Array(w.memory.buffer,w.output(),8192);
  let ready=false;
  return {memory,kept,blocks:reads.length,async project(file,x){
    verify(x instanceof Float32Array&&x.length===8192&&x.every(Number.isFinite));
    verify(file.getSize()===manifest.size,'Stored expert size changed');
    w.begin_expert();
    input.set(x);
    let bytes=0;
    const load=b=>{
      const dst=new Uint8Array(w.memory.buffer,offsets[b.slot??0],b.size);
      verify(file.read(dst,{at:b.at})===dst.length,'Short read from browser storage');
      bytes+=b.size;
      return sha(dst);
    };
    let pending;
    for(let i=0;i<reads.length;i++){
      const b=reads[i];
      if(!ready||i>=pinned)verify(await (pending??load(b))===b.hash,'Stored expert failed SHA-256');
      // No unverified block enters the arithmetic. The next hash is started
      // before the current projection, using a separate slot.
      pending=!serial&&i+1<reads.length&&(!ready||i+1>=pinned)?load(reads[i+1]):undefined;
      w.add_window(b.slot??0,b.size,mode);
    }
    verify(w.memory.buffer.byteLength===memory);
    ready=true;
    return {bytes,y:output.slice()};
  }};
}
