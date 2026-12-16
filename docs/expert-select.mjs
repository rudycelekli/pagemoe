// Exact variant. Transpose down columns by *packed pairs*, retaining the
// checkpoint order in the accumulator and a single shared scale per 32.
import {encode,decode,fp4} from './expert.mjs';
const scale=Float32Array.from({length:255},(_,i)=>2**(i-127));
function check(ok){if(!ok)throw Error('Invalid indexed expert page');}
// A scale is available before decoding its 32-weight group. Use it
// to select the shared pair distribution without transmitting a selector.
function pack(data,scales,stride,tables){
  const out=new Uint8Array(data.length);
  let p=out.length,state=8388608;
  for(let i=data.length-1;i>=0;i--){
    const {base,freq}=tables[scales[i>>stride]&15],c=data[i],f=freq[c];
    while(state>=524288*f){
      if(p<=5)return data.slice();
      out[--p]=state&255;state>>>=8;
    }
    state=Math.floor(state/f)*4096+base[c]+state%f;
  }
  if(p<=4)return data.slice();
  new DataView(out.buffer).setUint32(p-4,state,true);
  return out.slice(p-4);
}
function unpack(data,scales,stride,tables){
  const n=scales.length<<stride;
  if(data.length===n)return data.slice();
  check(data.length>=4&&data.length<n);
  const out=new Uint8Array(n);
  let state=new DataView(data.buffer,data.byteOffset,4).getUint32(0,true),p=4;
  check(state>=8388608&&state<2**31);
  for(let i=0;i<n;i++){
    const {base,freq,symbol}=tables[scales[i>>stride]&15],slot=state&4095,c=symbol[slot];
    out[i]=c;
    state=freq[c]*(state>>>12)+slot-base[c];
    while(state<8388608){check(p<data.length);state=state*256+data[p++];}
  }
  check(state===8388608&&p===data.length);
  return out;
}
export function indexPage(parts,tables){
  const [u,s,d,t]=parts,n=s.length;
  check(n>0&&n<=8192&&n%32===0&&u.length===16*n&&d.length===16*n&&t.length===n);
  const streams=[pack(u,s,4,tables[0]),encode(s,tables[1]),encode(t,tables[3])];
  for(let k=0;k<16;k++){
    const column=new Uint8Array(n);
    for(let i=0;i<n;i++)column[i]=d[i*16+k];
    streams.push(pack(column,t,0,tables[2]));
  }
  const buf=new Uint8Array(streams.reduce((v,a)=>v+a.length,76));
  const view=new DataView(buf.buffer);
  let p=76;
  for(let i=0;i<19;i++){
    buf.set(streams[i],p);
    p+=streams[i].length;
    view.setUint32(i*4,p,true);
  }
  return buf;
}

// Caller supplies a trusted, complete page. Count logical byte requests
// including its index. Nothing here measures physical disk or network I/O.
export function select(page,tables,x,y){
  const n=x.length;
  check(n===y.length&&n>0&&n<=8192&&n%32===0&&page.length>=76);
  const v=new DataView(page.buffer,page.byteOffset,76);
  let mask=0,read=76,raw=n*17,pairs=0,active=0;
  function end(i){return i<0?76:v.getUint32(i*4,true);}
  check(end(18)===page.length);
  for(let i=0;i<19;i++)check(end(i)>end(i-1)&&end(i)-end(i-1)<=(i===0?16*n:n));
  function pull(i,j,scales){
    const data=page.subarray(end(i-1),end(i));
    read+=data.length;
    return scales?unpack(data,scales,i===0?4:0,tables[j]):decode(data,n,tables[j]);
  }
  const s=pull(1,1),u=pull(0,0,s),h=new Float64Array(32);
  check(!s.includes(255));
  for(let i=0;i<32;i++){
    let dot=0;
    for(let j=0;j<n;j+=2){
      const byte=u[(i*n+j)>>1],a=scale[s[(i*n+j)>>5]];
      dot+=fp4[byte&15]*a*x[j];
      dot+=fp4[byte>>4]*a*x[j+1];
    }
    check(Number.isFinite(dot));
    if(dot>0){active++;h[i]=dot*dot;}
  }
  if(active){
    const t=pull(2,3),acc=new Float64Array(n);
    check(!t.includes(255));
    raw+=n;
    for(let k=0;k<16;k++){
      const a=h[k*2],b=h[k*2+1];
      if(a===0&&b===0)continue;
      const column=pull(3+k,2,t);
      mask|=1<<k;
      raw+=n;pairs++;
      for(let j=0;j<n;j++){
        const c=column[j],z=scale[t[j]];
        acc[j]+=fp4[c&15]*z*a;
        acc[j]+=fp4[c>>4]*z*b;
      }
    }
    for(let j=0;j<n;j++)y[j]+=acc[j];
  }
  return {read,raw,active,pairs,mask};
}
