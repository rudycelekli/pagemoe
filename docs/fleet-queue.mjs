import {tasks} from './fleet-core.mjs';
import {width} from './fleet-pack.mjs';
import {verify} from './window-core.mjs';

// Assign a lane to a projection, rather than pinning a lane to a position
// until all of its experts finish. Preserve ascending reduction order.
export async function queued(engine,tile,guided){
  verify(tile.length>0&&tile.length<=24);
  const ys=tile.map(()=>new Float64Array(width));
  let result;
  for(const [id,jobs] of tasks(tile)){
    for(let start=0;start<jobs.length;start+=4){
      const slice=jobs.slice(start,start+4);
      const lanes=slice.map(({lane,p})=>({x:tile[lane].x,ids:[id],p:[p]}));
      // A sorted queue knows whether this expert is needed again. Offer
      // speculation only for a continuation, without predicting another tile.
      result=await engine.run(lanes,guided&&start+4<jobs.length);
      for(const [i,{lane}] of slice.entries()){
        const dest=ys[lane],source=result.ys[i];
        for(let j=0;j<width;j++)dest[j]+=source[j];
      }
    }
  }
  verify(ys.every(y=>y.every(Number.isFinite)));
  return {...result,ys};
}
