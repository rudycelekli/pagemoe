import {verify} from './window-core.mjs';
import {methods} from './fleet-core.mjs';

export function run(entries,requests,method,limit,{signal,progress}={}){
  verify([...methods,'queue','eager','guided'].includes(method)&&requests.length>0);
  const firstOnly=['eager','guided'].includes(method);
  const size=['token','online'].includes(method)?1:(firstOnly||method==='queue'?24:4);
  const start=performance.now();
  return new Promise((resolve,reject)=>{
    const worker=new Worker(new URL('fleet-worker.mjs',import.meta.url),{type:'module'});
    const ys=[],trace=[];
    let first,setup;
    const stop=()=>{
      clearTimeout(timeout);worker.terminate();signal?.removeEventListener('abort',abort);
    };
    const error=reason=>{stop();reject(Error(reason));};
    const abort=()=>error('Stopped');
    const timeout=setTimeout(()=>error('Bank timed out'),240000);
    if(signal?.aborted)return abort();
    signal?.addEventListener('abort',abort,{once:true});
    worker.onerror=e=>error(e.message||'Could not run bank');
    worker.onmessage=({data})=>{
      const elapsed=performance.now()-start;
      if(data.error)return error(data.error);
      if(data.ready)setup=elapsed;
      else{
        first??=elapsed;
        ys.push(...data.ys);
        const item={n:ys.length,elapsed,forecast:data.forecast,stats:data.stats};
        trace.push(item);
        progress?.({...item,slots:data.slots,hot:data.hot});
        if(ys.length===requests.length){
          stop();
          resolve({ys,trace,first,setup,total:elapsed,stats:data.stats});
          return;
        }
      }
      // The scheduling worker can inspect only the tile already submitted.
      const tile=requests.slice(ys.length,ys.length+(firstOnly&&!ys.length?1:size));
      worker.postMessage({tile,more:ys.length+tile.length<requests.length});
    };
    worker.postMessage({entries,limit,method});
  });
}
