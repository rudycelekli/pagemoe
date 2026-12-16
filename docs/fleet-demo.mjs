import {probe} from './expert-source.mjs';
export const ids=[40,51,148,15,239,205,142,233];
// A deterministic stress test, not model router outputs.
export function demoRequests(count){
  const pairs=[[0,1],[0,2],[0,1],[1,2],[0,1],[1,2],[0,2],[0,1],
    [1,2],[0,1],[1,2],[0,2],[0,1],[0,2],[1,2],[0,1]];
  return pairs.map(([a,b],i)=>{
    const route=count===8?ids:[ids[a],ids[b]];
    return {x:probe(283+i),ids:route,p:route.map((_,j)=>2*(j+1)/(route.length*(route.length+1)))};
  });
}
