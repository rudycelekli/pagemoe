import {verify} from './window-core.mjs';

// Compare completed work, including reads, hashing, decoding and math.
// Use the median paired time ratio so one page fault cannot vote three times.
// In the 3% dead band choose the lower-traffic strategy.
export function decide(pairs){
  verify(pairs.length===3&&pairs.every(p=>Array.isArray(p)&&p.length===2&&p.every(t=>Number.isFinite(t)&&t>0)),
    'Invalid paired timings');
  const ratio=pairs.map(([a,b])=>b/a).sort((a,b)=>a-b)[1];
  return {pairs,ratio,save:ratio<=1.03};
}

export function controller(profile=null){
  const choices={},trained=[];
  if(profile){
    for(const key of ['dense','queue'])if(profile[key])choices[key]=decide(profile[key].pairs);
  }
  return {
    choices,trained,
    async select(key,sample){
      verify(['dense','queue'].includes(key));
      if(!choices[key]){
        const pairs=[];
        for(let i=0;i<3;i++){
          const times=[],results=[];
          for(const arm of i%2?[1,0]:[0,1]){
            const start=performance.now();
            results[arm]=await sample(i,Boolean(arm));
            times[arm]=Math.max(.001,performance.now()-start);
          }
          const [a,b]=results;
          verify(a instanceof Float64Array&&b instanceof Float64Array&&a.length>0&&
            a.length===b.length&&a.every((v,j)=>Number.isFinite(v)&&Object.is(v,b[j])),
            'Calibration outputs differ');
          pairs.push(times);
        }
        choices[key]=decide(pairs);
        trained.push(key);
      }
      return choices[key].save;
    }
  };
}
