import {MiB,plan,verify} from './window-core.mjs';

// The cap is an upper bound. A one-off request can use less memory.
export function candidates(manifest,limit){
  const full=plan(manifest,limit).kept===manifest.size;
  const base=full?['whole','progressive']:['serial','overlap'];
  return limit>3*MiB?['small',...base]:base;
}

export function options(name,limit){
  verify(limit>=3*MiB&&['whole','progressive','serial','overlap','small'].includes(name));
  return {limit:name==='small'?3*MiB:limit,mode:4,serial:['small','serial'].includes(name),
    progressive:name==='progressive'};
}

export function choose(manifest,limit,profile,count){
  verify([1,3].includes(count)&&Number.isInteger(limit/MiB));
  const names=candidates(manifest,limit);
  if(!profile)return {name:count===1?names[0]:names[names.length-1],names};
  const scores=names.map(name=>{
    const records=profile[name];
    verify(records?.length===2&&records.every(r=>r.limit===limit&&r.memory>0&&r.memory<=options(name,limit).limit&&
      Number.isFinite(r.total)&&r.total>=r.first&&r.first>0),'Invalid calibration');
    const field=count===1?'first':'total';
    return (records[0][field]+records[1][field])/2;
  });
  // Favor the lower-memory or simpler schedule within 3% of the best time.
  const index=scores.findIndex(s=>s<=Math.min(...scores)*1.03);
  return {name:names[index],scores,names};
}
