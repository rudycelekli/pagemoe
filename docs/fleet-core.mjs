import {MiB,sha,verify} from './window-core.mjs';
import {width,slotBytes,mix} from './fleet-pack.mjs';

export const methods=['token','online','group','retain','predict'];

// Recency-weighted frequency of inclusion in a submitted tile. Bound the
// state by the number of experts. No route or input from a later tile.
export class History {
  constructor(){this.score=new Map();this.round=0;this.credit=1;}
  see(ids){
    this.round++;
    for(const [id,v] of this.score)this.score.set(id,.75*v);
    for(const id of ids)this.score.set(id,(this.score.get(id)||0)+1);
  }
  forecast(){
    if(this.credit<=0&&this.round%3!==0)return null;
    let next=null,high=0;
    for(const [id,v] of this.score)if(v>high){next=id;high=v;}
    return next;
  }
  feedback(hit){this.credit=Math.max(-1,Math.min(3,this.credit+(hit?1:-1)));}
}

export function tasks(tile){
  const byId=new Map();
  for(const [lane,r] of tile.entries()){
    verify(r.x instanceof Float32Array&&r.x.length===width&&r.x.every(Number.isFinite));
    verify(r.ids.length>0&&r.ids.length<=8&&r.ids.length===r.p.length&&new Set(r.ids).size===r.ids.length);
    for(let j=0;j<r.ids.length;j++){
      const id=r.ids[j];
      const jobs=byId.get(id)||[];
      jobs.push({lane,p:r.p[j]});
      byId.set(id,jobs);
    }
  }
  // Same ascending expert order as PageMoE's native routed branch.
  return [...byId].sort(([a],[b])=>a-b);
}

export function bank(module,entries,limit,method){
  verify(methods.includes(method)&&Number.isSafeInteger(limit)&&limit>=3*MiB&&limit<=16*MiB);
  const count=Math.floor((limit-MiB)/slotBytes),w=new WebAssembly.Instance(module).exports;
  w.clear_lanes();
  w.prepare_windows(count*slotBytes);
  const slots=Array.from({length:count},(_,i)=>({i,ptr:w.reserve_window(slotBytes),last:0}));
  const memory=w.memory.buffer.byteLength;
  verify(memory<=limit,'Shared Wasm limit exceeded');
  const input=new Float32Array(w.memory.buffer,w.input(),width);
  const learner=new History(),learn=['online','retain','predict'].includes(method);
  const predict=['online','predict'].includes(method);
  const stats={memory,slots:count,reads:0,bytes:0,hits:0,saved:0,guesses:0,useful:0,wasted:0,
    predictedBytes:0,evictions:0,projections:0,scans:0};
  let tick=0,guess=null,failed=false;
  const resident=(id,j)=>slots.find(s=>s.id===id&&s.j===j);
  // Age dominates for LRU. Learned retention spends spare slots on large
  // blocks of frequent experts, discounting all but the first two blocks.
  function value(s){
    if(s.id===undefined)return -1;
    if(s.leased)return Infinity;
    return learn?(learner.score.get(s.id)||0)*s.size/(s.j<2?1:4):0;
  }
  function read(id,j,busy,forecast=false,extra=null){
    const entry=entries.get(id),block=entry.blocks[j];
    let s=resident(id,j);
    const preloaded=s?.leased;
    if(s){
      verify(s!==busy&&!forecast);
      if(preloaded){stats.useful++;learner.feedback(true);s.leased=false;}
      else{stats.hits++;stats.saved+=block.size;}
    }else{
      let lowest=Infinity;
      for(const alt of slots){
        if(alt===busy||alt===extra)continue;
        const v=value(alt);
        if(v<lowest||(s&&v===lowest&&alt.last<s.last)){s=alt;lowest=v;}
      }
      verify(s,'No free expert slot');
      if(s.id!==undefined)stats.evictions++;
      const bytes=new Uint8Array(w.memory.buffer,s.ptr,block.size);
      verify(entry.file.read(bytes,{at:block.at})===block.size,'Short expert read');
      stats.reads++;stats.bytes+=block.size;
      Object.assign(s,{id,j,size:block.size,leased:forecast,
        valid:sha(bytes).then(h=>h===block.hash,()=>false)});
    }
    s.last=++tick;
    return s;
  }
  async function tileRun(tile,more){
    verify(!failed&&tile.length>0&&tile.length<=4);
    const groups=tasks(tile),ids=groups.map(([id])=>id);
    if(guess){
      verify(await guess.valid,'Prefetch integrity failure');
      if(!ids.includes(guess.id)){
        learner.feedback(false);stats.wasted+=guess.size;
        guess.id=undefined;guess.leased=false;
      }
      guess=null;
    }
    if(learn)learner.see(ids);
    const next=predict&&more?learner.forecast():null;
    const ys=tile.map(()=>new Float64Array(width));
    for(const [index,[id,jobs]] of groups.entries()){
      const e=entries.get(id);
      verify(e&&e.file.getSize()===e.size,'Missing or changed expert file');
      stats.scans++;stats.projections+=jobs.length;
      w.clear_lanes();
      let current=read(id,0,null);
      for(let j=0;j<e.blocks.length;j++){
        verify(await current.valid,'Expert block integrity failure');
        const block=e.blocks[j],last=j===e.blocks.length-1;
        const pending=last?null:read(id,j+1,current);
        if(j===e.blocks.length-2&&index===groups.length-1&&next!==null){
          // Submit at most one real storage read before the next tile arrives.
          const k=entries.get(next).blocks.findIndex((_,b)=>!resident(next,b));
          if(k>=0){
            guess=read(next,k,current,true,pending);
            stats.guesses++;stats.predictedBytes+=guess.size;
          }
        }
        const scale=last?new Float32Array(w.memory.buffer.slice(current.ptr+block.weights,current.ptr+block.size)):null;
        for(const {lane,p} of jobs){
          w.swap_lane(lane);
          if(block.weights){
            input.set(tile[lane].x);
            w.add_window(current.i,block.weights,4);
          }
          if(last)mix(ys[lane],new Float64Array(w.memory.buffer,w.output(),width),scale,p);
          w.swap_lane(lane);
        }
        current=pending;
      }
    }
    verify(memory===w.memory.buffer.byteLength&&ys.every(y=>y.every(Number.isFinite)));
    return {ys,stats:{...stats},forecast:guess?.id??null,
      slots:slots.map(s=>[s.id,s.j]),hot:[...learner.score].sort((a,b)=>b[1]-a[1]).slice(0,4)};
  }
  let running=false;
  return {async run(tile,more){
    verify(!running&&!failed,'Bank cannot be reused');
    running=true;
    try{return await tileRun(tile,more);}
    catch(e){failed=true;throw e;}
    finally{running=false;}
  }};
}
