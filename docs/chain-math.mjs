import {verify} from './window-core.mjs';

export function norm(x,scale) {
  let square=0;
  for (const v of x) square+=v*v;
  const rms=Math.sqrt(square/x.length+1e-12);
  return Float32Array.from(x,(v,i)=>v/rms*scale[i]);
}

export function residual(xs,branch,scale,weight) {
  return xs.map((x,p)=>{
    const y=norm(branch[p],scale);
    return x.map((v,i)=>{
      const gate=1/(1+Math.exp(-weight[i]));
      return gate*y[i]+Math.sqrt((1+gate)/(1+Math.exp(weight[i])))*v;
    });
  });
}

export function route(logits,bias) {
  const scores=Float64Array.from(logits,v=>1/(1+Math.exp(-v)));
  const ids=Array.from(scores.keys()).sort((i,j)=>(scores[j]+bias[j])-(scores[i]+bias[i])).slice(0,8);
  const sum=ids.reduce((a,i)=>a+scores[i],0);
  verify(Number.isFinite(sum)&&sum>0,'Invalid gate');
  return {ids,p:ids.map(i=>scores[i]/(sum+1e-20)*Math.sqrt(8))};
}

// Every fourth block uses global attention without rotary positions. At
// most eight positions fit here, well inside the local sliding window.
export function attend(qkv,qScale,kScale,global=false) {
  const keys=[],values=[];
  function rotary(v,pos,scale) {
    const h=norm(v,scale);
    if(global)return h;
    for(let i=0;i<128;i+=2){
      const angle=pos*1e6**(-i/128),c=Math.cos(angle),s=Math.sin(angle);
      const a=h[i],b=h[i+1];
      h[i]=a*c-b*s; h[i+1]=a*s+b*c;
    }
    return h;
  }
  return qkv.map((row,pos)=>{
    const head=h=>row.subarray(h*128,h*128+128);
    keys.push(Array.from({length:8},(_,h)=>rotary(head(64+h),pos,kScale)));
    values.push(row.subarray(9216));
    const out=new Float32Array(8192);
    for(let h=0;h<64;h++){
      const q=rotary(head(h),pos,qScale),kv=h>>3;
      const scores=keys.map(k=>{
        let sum=0;
        for(let i=0;i<128;i++)sum+=q[i]*k[kv][i];
        return sum/Math.sqrt(128);
      });
      const max=Math.max(...scores),a=scores.map(s=>Math.exp(s-max));
      const sum=a.reduce((x,y)=>x+y);
      for(let i=0;i<128;i++){
        let v=0;
        for(let j=0;j<a.length;j++)v+=a[j]*values[j][kv*128+i];
        out[128*h+i]=v/sum;
      }
    }
    return out;
  });
}
