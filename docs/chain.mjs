import {forecast,lookahead} from './early-route.mjs';
import {controller} from './controller.mjs';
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
  const magic=decoder.decode(tail.slice(36));
  verify(['PMCHAIN1','PMUNION1'].includes(magic)&&length<=16*1024*1024&&length<end,'Invalid bank');
  const data=await read(file,end-length,length);
  const digest=await sha(data);
  verify(digest===hex(tail.slice(0,32)),'Index digest mismatch');
  const {ids,revision:rev,files,palettes,controls=false,depth=3,dual=controls,groups={},seal=null}=JSON.parse(decoder.decode(data));
  verify(rev===revision&&Array.isArray(ids)&&ids.length>=1&&ids.length<=8&&
    ids.every(v=>Number.isInteger(v)&&v>=0&&v<262144),'Unsupported prompt');
  verify(Number.isInteger(depth)&&depth>=3&&depth<=16&&typeof dual==='boolean','Unsupported depth');
  verify(magic==='PMUNION1'?Array.isArray(seal)&&seal.length===depth&&!dual&&ids.length===4:
    seal===null,'Invalid reference checkpoints');
  for(let layer=1;layer<depth;layer++){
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
  const runs=new Map();
  for(const list of Object.values(files)){
    for(let i=0;i<list.length;i++){
      const offset=list[i][0],group=groups[offset];
      if(!group)continue;
      const [count,n,hash]=group;
      verify(Number.isInteger(count)&&count>=2&&i+count<=list.length&&n<=2*SLOT&&
        /^[0-9a-f]{64}$/.test(hash),'Invalid read group');
      let bytes=0;
      for(let j=i;j<i+count;j++){
        verify(list[j][0]===offset+bytes,'Fragmented read group');
        bytes+=list[j][1];
      }
      verify(bytes===n,'Group length mismatch');
      runs.set(list[i],{count,range:[offset,n,hash,0]});
      i+=count-1;
    }
  }
  verify(runs.size===Object.keys(groups).length,'Overlapping or missing read groups');
  return {ids,files,palettes,controls,depth,dual,seal,runs,digest,indexBytes:length+44,file};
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

export async function execute(module,bank,method='packed',progress=()=>{},inspect=()=>{},options={}) {
  verify(methods.includes(method)&&(bank.controls||method.startsWith('packed')),'Layout unavailable');
  const policy=options.adapt?controller(options.profile):null;
  const start=performance.now(),w=new WebAssembly.Instance(module).exports;
  w.clear_lanes();w.prepare_windows(4*SLOT);
  const ptr=Array.from({length:4},()=>w.reserve_window(SLOT));
  const mem=w.memory.buffer;
  verify(mem.byteLength<=3*1048576);
  const slot=ptr.map(p=>new Uint8Array(mem,p,SLOT));
  const input=new Float32Array(mem,w.input(),N),out=new Float64Array(mem,w.output(),N);
  const stats={wasm:mem.byteLength,bytes:0,reads:0,scans:0,denseBytes:0,expertBytes:0};
  let serial=method.endsWith('Serial'),packed=method.startsWith('packed');
  verify(!(options.plain&&!bank.dual),'Alternate dense layout missing');
  if(options.plain)packed=false;
  const calibration={ms:0,bytes:0};
  async function learn(key,sample){
    if(policy.choices[key])return policy.choices[key].save;
    const t=performance.now(),before=stats.bytes;
    const save=await policy.select(key,sample);
    calibration.ms+=performance.now()-t;
    calibration.bytes+=stats.bytes-before;
    return save;
  }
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
  function schedule(list,i=0){
    const run=options.grouped&&bank.runs?.get(list[i]);
    const join=run&&i+run.count<=list.length;
    const range=join?run.range:list[i];
    const pending=load(range);
    pending.catch(()=>{});
    return {pending,count:join?run.count:1,bytes:range[1]};
  }
  const ahead=lookahead(schedule);
  if(options.pipeline)Object.assign(stats,{predictions:[],prefetches:0});
  async function* stream(list,first=null) {
    let next=first||schedule(list);
    for(let i=0;i<list.length;){
      const {pending,count}=next;
      const packet=await pending;
      if(i+count<list.length)next=schedule(list,i+count);
      if(count===1){yield packet;i++;continue;}
      let pos=0;
      for(let j=0;j<count;j++){
        const [,size,,kind]=list[i++];
        yield {buf:packet.buf.subarray(pos,pos+size),kind};
        pos+=size;
      }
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
  for(let layer=0;layer<(bank.depth??3);layer++){
    const base=layer+'.',ff='feed_forward.',begin=performance.now();
    const get=(s,n)=>vector(base+s,n);
    const normalize=async (x,s)=>{const scale=await get(s);return x.map(v=>norm(v,scale));};
    async function matrix(x,name,rows,early=null) {
      const cols=x[0].length, per=SLOT/2/cols;
      const layout=usePacked=>blocks(base+name+(usePacked?'':'.raw'),rows/per);
      const ys=x.map(()=>new Float32Array(rows));

      // Single slab serves all positions, even when demand exceeds the lane count.
      const interleave=(p,lanes)=>{
        const scratch=new Float32Array(mem,ptr[p?3:1],SLOT/4);
        for(let i=0;i<cols;i++)for(let j=0;j<lanes;j++)scratch[i*lanes+j]=x[p+j][i];
      };
      for(let p=0;p<x.length;p+=4)interleave(p,Math.min(4,x.length-p));
      async function multiply(list,usePacked,dest){
        let offset=0;
        for await(const {buf,kind} of stream(list)){
          verify(kind===0?buf.length===SLOT:kind===1&&usePacked);
          stats.denseBytes+=buf.length;
          slot[0].set(buf);
          if(kind)w.expand_bf16(SLOT/2,buf.length);
          for(let p=0;p<x.length;p+=4){
            const lanes=Math.min(4,x.length-p);
            if(options.four&&lanes===4&&p===0)w.matrix_four(kind?2:0,per,cols);
            else w.matrix(kind?2:0,p?3:1,per,cols,lanes);
            for(let i=0;i<per;i++)for(let j=0;j<lanes;j++)dest[p+j][offset+i]=out[i*lanes+j];
          }
          offset+=per;
          if(early&&offset===32)early(dest.map(row=>row.subarray(0,32)));
        }
      }
      if(policy&&bank.dual&&!policy.choices.dense){
        packed=await learn('dense',async (round,flag)=>{
          const n=16,probe=x.map(()=>new Float64Array(per*n));
          await multiply(layout(flag).slice(round*n,(round+1)*n),flag,probe);
          return Float64Array.from(probe.flatMap(row=>Array.from(row)));
        });
      }else if(policy&&bank.dual)packed=policy.choices.dense.save;
      await multiply(layout(packed),packed,ys);
      return ys;
    }
    const h=await normalize(xs,'attention_norm.weight');
    const qkv=await matrix(h,'attention.wqkv.weight',10240);
    const a=attend(qkv,await get('attention.q_norm.weight',128),await get('attention.k_norm.weight',128),layer%4===3);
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
      let guess=null;
      const bias=await get(ff+'router_bias',256);
      const logits=await matrix(hidden,ff+'gate_kernel',256,options.predict?partial=>{
        const id=forecast(partial,bias.subarray(0,32));
        const issued=ahead.start(id,bank.files[base+'e'+id]);
        guess={layer,id,issued};
      }:null);
      const tile=logits.map((v,i)=>({x:hidden[i],...route(v,bias)}));
      routes.push(...tile.map(r=>r.ids));
      const queue=tasks(tile);
      if(guess){
        const rank=queue.findIndex(([id])=>id===guess.id);
        stats.predictions.push({...guess,rank});
        if(rank<0)await ahead.drain();
      }
      for(const [q,[id,jobs]] of queue.entries()){
        const list=blocks(base+'e'+id+suffix,128);
        let first=null;
        if(options.pipeline){
          ahead.start(id,list);
          first=ahead.take(id,list);
          if(first)stats.prefetches++;
          if(q+1<queue.length){
            const next=queue[q+1][0];
            ahead.start(next,blocks(base+'e'+next+suffix,128));
          }
        }
        const scale=await get(ff+'expert_output_norm.scale'+id);
        // Queue only actual demand. Replay each block across the active
        // lanes before eviction, without changing the per-position sum.
        async function project(batch,pages,probe){
          if(!probe)stats.scans++;
          w.clear_lanes();
          const packet=probe?null:first;
          if(!probe)first=null;
          for await(const {buf,kind} of stream(pages,packet)){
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
            const values=new Float64Array(mem,w.output(),N);
            if(probe)probe.set(values,job.offset*N);
            else mix(y[job.lane],values,scale,job.p);
            w.swap_lane(lane);
          }
        }
        if(policy&&jobs.length>1){
          serial=!await learn('queue',async (round,queue)=>{
            const probe=new Float64Array(2*N);
            const pages=list.slice(16*round,16*(round+1));
            const sample=jobs.slice(0,2).map((job,offset)=>({...job,offset}));
            if(queue)await project(sample,pages,probe);
            else for(const job of sample)await project([job],pages,probe);
            return probe;
          });
        }
        for(let j=0;j<jobs.length;j+=serial?1:4){
          await project(jobs.slice(j,j+(serial?1:4)),list,null);
        }
      }
    }
    xs=await combine(xs,y,'ffn');
    verify(w.memory.buffer===mem&&xs.every(v=>v.every(Number.isFinite)),'Invalid layer output');
    const hashes=await Promise.all(xs.map(sha));
    if(bank.seal)verify(JSON.stringify([hashes,routes])===JSON.stringify(bank.seal[layer]),
      'Specialized bank differs from reference at block '+layer);
    const step={layer,hashes,routes,ms:performance.now()-begin,bytes:stats.bytes};
    checkpoints.push(step);
    progress(step);
    inspect(xs);
  }
  const result={method,stats,checkpoints,ms:performance.now()-start};
  if(policy)result.policy={...calibration,choices:policy.choices,trained:policy.trained,packed,queue:!serial};
  return result;
}
