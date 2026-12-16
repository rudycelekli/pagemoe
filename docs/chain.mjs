import {sha,verify} from './window-core.mjs';
import {mix,width as N,slotBytes as SLOT} from './fleet-pack.mjs';
import {tasks} from './fleet-core.mjs';
import {norm,attend,route,residual} from './chain-math.mjs';

export const methods=['rawSerial','rawQueue','compact','palette','packedSerial','packed'];
const revision='6c3135eb42c8ef2ae46eb693e1a503f57432ff26';
const hex=bytes=>Array.from(bytes,b=>b.toString(16).padStart(2,'0')).join('');
const decoder=new TextDecoder();
const read=async (file,a,n)=>new Uint8Array(await file.slice(a,a+n).arrayBuffer());

export async function openBank(file) {
  const end=file.size-44;
  verify(Number.isSafeInteger(end)&&end>0,'Truncated bank');
  const tail=await read(file,end,44);
  const length=new DataView(tail.buffer).getUint32(32,true);
  verify(decoder.decode(tail.slice(36))==='PMCHAIN1'&&length<=16*1024*1024&&length<end,'Invalid bank');
  const data=await read(file,end-length,length);
  const digest=await sha(data);
  verify(digest===hex(tail.slice(0,32)),'Index digest mismatch');
  const {ids,revision:rev,files,palettes,controls}=JSON.parse(decoder.decode(data));
  verify(rev===revision&&Array.isArray(ids)&&ids.length>=1&&ids.length<=8&&
    ids.every(v=>Number.isInteger(v)&&v>=0&&v<262144),'Unsupported prompt');
  for(const layer of [1,2]){
    const p=palettes[layer];
    verify(Array.isArray(p)&&p.length===15&&new Set(p).size===15&&
      p.every(x=>Number.isInteger(x)&&x>=0&&x<255),'Bad palette');
  }
  const ranges=Object.values(files).flat().sort((a,b)=>a[0]-b[0]);
  let at=0;
  for(const [offset,n,hash,kind] of ranges){
    verify(at===offset&&Number.isInteger(n)&&n>0&&n<=SLOT&&/^[0-9a-f]{64}$/.test(hash)&&
      [0,1,2].includes(kind),'Invalid block');
    at+=n;
  }
  verify(at===end-length,'Incomplete bank');
  return {ids,files,palettes,controls,digest,indexBytes:length+44,file};
}

// Restore the compact page in the weight slot, preserving every scale byte.
export function expandPage(src,dest,table) {
  const view=new DataView(src.buffer,src.byteOffset,src.byteLength);
  let mask=view.getUint32(0,true),n=0;
  while(mask){mask&=mask-1;n++;}
  const start=4+2*n+n*N/2, count=n*N/32+(n?N:0);
  let at=start+count/2;
  verify(at<=src.length);
  dest.set(src.subarray(0,start));
  for(let i=0;i<count;i++){
    const c=(src[start+(i>>1)]>>(4*(i&1)))&15;
    dest[start+i]=c===15?src[at++]:table[c];
  }
  let size=0;
  for(let i=0;i<n;i++)size+=view.getUint16(4+2*i,true);
  verify(at+size===src.length,'Corrupt scale escapes');
  dest.set(src.subarray(at),start+count);
  return start+count+size;
}

export async function execute(module,bank,method='packed',progress=()=>{},inspect=()=>{}) {
  verify(methods.includes(method)&&(bank.controls||method.startsWith('packed')),'Layout unavailable');
  const start=performance.now(),w=new WebAssembly.Instance(module).exports;
  w.clear_lanes();w.prepare_windows(4*SLOT);
  const ptr=Array.from({length:4},()=>w.reserve_window(SLOT));
  const mem=w.memory.buffer;
  verify(mem.byteLength<=3*1048576);
  const slot=ptr.map(p=>new Uint8Array(mem,p,SLOT));
  const input=new Float32Array(mem,w.input(),N),out=new Float64Array(mem,w.output(),N);
  const stats={wasm:mem.byteLength,bytes:0,reads:0,scans:0,denseBytes:0,expertBytes:0};
  const serial=method.endsWith('Serial'),packed=method.startsWith('packed');
  const suffix=method.startsWith('raw')?'.raw':method==='compact'?'.compact':'';
  function blocks(name,count) {
    const list=bank.files[name];
    verify(Array.isArray(list)&&list.length===count,'Missing or malformed bank entry '+name);
    return list;
  }
  async function load([at,n,hash,kind]) {
    const buf=await read(bank.file,at,n);
    verify(buf.length===n&&await sha(buf)===hash,'Weight digest mismatch');
    stats.bytes+=n;stats.reads++;
    return {buf,kind};
  }
  // Hold only the next verified block in flight. A failed prefetch cannot enter Wasm.
  async function* stream(list) {
    let next=load(list[0]);
    for(let i=0;i<list.length;i++){
      const packet=await next;
      if(i+1<list.length){next=load(list[i+1]);next.catch(()=>{});}
      yield packet;
    }
  }
  async function vector(name,length=N) {
    const {buf,kind}=await load(blocks(name,1)[0]);
    verify(!kind&&buf.length===4*length,'Wrong vector size');
    const values=new Float32Array(buf.buffer);
    verify(values.every(Number.isFinite));
    return values;
  }
  const embedding=await vector('emb',N*bank.ids.length);
  let xs=bank.ids.map((_,i)=>embedding.subarray(i*N,(i+1)*N));
  const checkpoints=[];
  for(let layer=0;layer<3;layer++){
    const base=layer+'.',ff='feed_forward.',begin=performance.now();
    const get=(s,n)=>vector(base+s,n);
    const normalize=async (x,s)=>{const scale=await get(s);return x.map(v=>norm(v,scale));};
    async function matrix(x,name,rows) {
      const cols=x[0].length, per=SLOT/2/cols;
      const list=blocks(base+name+(packed?'':'.raw'),rows/per);
      const ys=x.map(()=>new Float32Array(rows));

      // Single slab serves all positions, even when demand exceeds the lane count.
      const interleave=(p,lanes)=>{
        const scratch=new Float32Array(mem,ptr[p?3:1],SLOT/4);
        for(let i=0;i<cols;i++)for(let j=0;j<lanes;j++)scratch[i*lanes+j]=x[p+j][i];
      };
      for(let p=0;p<x.length;p+=4)interleave(p,Math.min(4,x.length-p));
      let offset=0;
      for await(const {buf,kind} of stream(list)){
        verify(kind===0?buf.length===SLOT:kind===1&&packed);
        stats.denseBytes+=buf.length;
        slot[0].set(buf);
        if(kind)w.expand_bf16(SLOT/2,buf.length);
        for(let p=0;p<x.length;p+=4){
          const lanes=Math.min(4,x.length-p);
          w.matrix(kind?2:0,p?3:1,per,cols,lanes);
          for(let i=0;i<per;i++)for(let j=0;j<lanes;j++)ys[p+j][offset+i]=out[i*lanes+j];
        }
        offset+=per;
      }
      return ys;
    }
    const h=await normalize(xs,'attention_norm.weight');
    const qkv=await matrix(h,'attention.wqkv.weight',10240);
    const a=attend(qkv,await get('attention.q_norm.weight',128),await get('attention.k_norm.weight',128));
    const z=await matrix(a,'attention.wo.weight',N);
    const combine=async (v,b,s)=>residual(v,b,await get('post_'+s+'_norm.weight'),await get('post_'+s+'_residual.scale'));
    xs=await combine(xs,z,'attention');
    const hidden=await normalize(xs,'ffn_norm.weight');
    const up=await matrix(hidden,ff+(layer?'shared_up_proj':'up.weight'),layer?N:32768);
    for(const row of up)for(let j=0;j<row.length;j++)row[j]=row[j]>0?row[j]*row[j]:0;
    let y=await matrix(up,ff+(layer?'shared_down_proj':'down.weight'),N);
    const routes=[];
    if(layer){
      y=(await normalize(y,ff+'shared_expert_output_norm.scale')).map(v=>new Float64Array(v));
      const logits=await matrix(hidden,ff+'gate_kernel',256);
      const bias=await get(ff+'router_bias',256);
      const tile=logits.map((v,i)=>({x:hidden[i],...route(v,bias)}));
      routes.push(...tile.map(r=>r.ids));
      for(const [id,jobs] of tasks(tile)){
        const scale=await get(ff+'expert_output_norm.scale'+id);
        const list=blocks(base+'e'+id+suffix,128);
        // Queue only actual demand. Replay each block across the active
        // lanes before eviction, without changing the per-position sum.
        for(let j=0;j<jobs.length;j+=serial?1:4){
          const batch=jobs.slice(j,j+(serial?1:4));
          stats.scans++;
          w.clear_lanes();
          for await(const {buf,kind} of stream(list)){
            verify(kind===0||(kind===2&&!suffix));
            stats.expertBytes+=buf.length;
            const size=kind?expandPage(buf,slot[0],bank.palettes[layer]):buf.length;
            if(!kind)slot[0].set(buf);
            for(const [lane,job] of batch.entries()){
              input.set(hidden[job.lane]);
              w.swap_lane(lane);
              w.add_window(0,size,suffix==='.raw'?0:4);
              w.swap_lane(lane);
            }
          }
          for(const [lane,job] of batch.entries()){
            w.swap_lane(lane);
            // Swapping a lane also swaps the allocation behind w.output().
            mix(y[job.lane],new Float64Array(mem,w.output(),N),scale,job.p);
            w.swap_lane(lane);
          }
        }
      }
    }
    xs=await combine(xs,y,'ffn');
    verify(w.memory.buffer===mem&&xs.every(v=>v.every(Number.isFinite)),'Invalid layer output');
    const hashes=await Promise.all(xs.map(sha));
    const step={layer,hashes,routes,ms:performance.now()-begin,bytes:stats.bytes};
    checkpoints.push(step);
    progress(step);
    inspect(xs);
  }
  return {method,stats,checkpoints,ms:performance.now()-start};
}
