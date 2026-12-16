// One bank shared across experts. Choose an up context using only the decoded
// scale ranks and a down context by the byte distribution of each neuron pair.
import {fp4} from './expert.mjs';
const scale=Float32Array.from({length:255},(_,i)=>2**(i-127));
function check(ok){if(!ok)throw Error('Invalid bank page');}
function model(counts){
  const n=counts.reduce((a,b)=>a+b,0);
  check(counts.length===256&&n>0&&counts.every(v=>Number.isSafeInteger(v)&&v>=0));
  const target=Float64Array.from(counts,c=>c*65280/n+1);
  const f=Uint16Array.from(target,v=>Math.min(65535,Math.floor(v)));
  const order=Array.from(f.keys()).sort((a,b)=>(target[b]-f[b])-(target[a]-f[a]));
  const left=65536-f.reduce((a,b)=>a+b,0);
  for(let i=0;i<left;i++)f[order[i]]++;
  const base=new Uint16Array(256),sym=new Uint8Array(65536);
  let p=0;
  for(let i=0;i<256;i++){base[i]=p;sym.fill(i,p,p+f[i]);p+=f[i];}
  check(p===65536);
  return {base,sym,f,loss:Float64Array.from(f,v=>16-Math.log2(v))};
}

function pack(data,models,ctx){
  const out=new Uint8Array(data.length);
  let p=out.length,state=8388608;
  for(let i=data.length-1;i>=0;i--){
    const m=ctx?models[ctx[i>>4]]:models,c=data[i],f=m.f[c];
    while(state>=32768*f){
      if(p<=5)return data.slice();
      out[--p]=state&255;state>>>=8;
    }
    state=Math.floor(state/f)*65536+m.base[c]+state%f;
  }
  if(p<=4)return data.slice();
  new DataView(out.buffer).setUint32(p-4,state,true);
  return out.slice(p-4);
}
function unpack(data,n,models,ctx){
  if(data.length===n)return data.slice();
  check(data.length>=4&&data.length<n);
  const out=new Uint8Array(n);
  let state=new DataView(data.buffer,data.byteOffset,4).getUint32(0,true),p=4;
  check(state>=8388608&&state<2**31);
  for(let i=0;i<n;i++){
    const m=ctx?models[ctx[i>>4]]:models,slot=state&65535,c=m.sym[slot];
    out[i]=c;
    state=m.f[c]*(state>>>16)+slot-m.base[c];
    while(state<8388608){check(p<data.length);state=state*256+data[p++];}
  }
  check(p===data.length&&state===8388608);
  return out;
}

function relative(s){
  const centers=new Uint8Array(32),delta=new Uint8Array(s.length);
  const len=s.length/32;
  for(let r=0;r<32;r++){
    const row=s.subarray(r*len,r*len+len);
    const mean=Math.round(row.reduce((a,b)=>a+b,0)/len);
    centers[r]=mean;
    for(let j=0;j<len;j++)delta[r*len+j]=row[j]-mean;
  }
  return {centers,delta};
}
function ranks(s){
  const len=s.length/32,ctx=new Uint8Array(s.length);
  for(let r=0;r<32;r++){
    const hist=new Uint16Array(256);
    for(let j=0;j<len;j++)hist[s[r*len+j]]++;
    let below=0;
    for(let j=0;j<256;j++){
      const count=hist[j];
      hist[j]=Math.floor((16*below+8*count)/len);
      below+=count;
    }
    for(let j=0;j<len;j++)ctx[r*len+j]=hist[s[r*len+j]];
  }
  return ctx;
}

function histogram(data){
  const counts=new Uint32Array(256);
  for(const v of data)counts[v]++;
  return counts;
}
function add(a,b){for(let i=0;i<a.length;i++)a[i]+=b[i];}
function make(){return Array.from({length:16},()=>new Float64Array(256));}
export function trainer(){
  const u=make(),d=make(),s=new Float64Array(256),t=new Float64Array(256);
  function observe(up,us,down,ds){
    check(up.length===us.length*16&&down.length===ds.length*16&&us.length%32===0);
    const ctx=ranks(us);
    add(s,histogram(relative(us).delta));add(t,histogram(ds));
    for(let i=0;i<up.length;i++)u[ctx[i>>4]][up[i]]++;
    for(let j=0;j<16;j++){
      const counts=new Uint32Array(256);
      for(let i=j;i<down.length;i+=16)counts[down[i]]++;
      let h=0;
      for(const c of counts)if(c)h-=c/ds.length*Math.log2(c/ds.length);
      add(d[Math.min(15,Math.floor(2*h))],counts);
    }
  }
  function fit(rows){
    const all=new Float64Array(256);
    for(const row of rows)add(all,row);
    return rows.map(row=>model(row.reduce((a,b)=>a+b,0)<4096?all:row));
  }
  return {observe,finish:()=>({u:fit(u),d:fit(d),s:model(s),t:model(t)})};
}
function choose(data,models){
  const h=histogram(data);
  let best=Infinity,id=0;
  for(let j=0;j<16;j++){
    let sum=0;
    for(let i=0;i<256;i++)sum+=h[i]*models[j].loss[i];
    if(sum<best){best=sum;id=j;}
  }
  return id;
}
// 76 bytes of stream ends, 32 up centers, 8 bytes of paired table IDs.
export function indexPage([u,s,d,t],bank){
  const n=s.length;
  check(n>0&&n<=8192&&n%32===0&&u.length===16*n&&d.length===16*n&&t.length===n);
  const {centers,delta}=relative(s);
  const streams=[pack(u,bank.u,ranks(s)),pack(delta,bank.s),pack(t,bank.t)];
  const ids=new Uint8Array(8);
  for(let k=0;k<16;k++){
    const column=new Uint8Array(n);
    for(let i=0;i<n;i++)column[i]=d[i*16+k];
    const id=choose(column,bank.d);
    ids[k>>1]|=id<<((k&1)*4);
    streams.push(pack(column,bank.d[id]));
  }
  const buf=new Uint8Array(streams.reduce((v,a)=>v+a.length,116));
  const view=new DataView(buf.buffer);
  buf.set(centers,76);buf.set(ids,108);
  let p=116;
  for(let i=0;i<19;i++){
    buf.set(streams[i],p);p+=streams[i].length;
    view.setUint32(i*4,p,true);
  }
  return buf;
}
function reader(page,n,bank){
  check(n>0&&n<=8192&&n%32===0&&page.length>=116);
  const v=new DataView(page.buffer,page.byteOffset,76);
  const end=i=>i<0?116:v.getUint32(i*4,true);
  check(end(18)===page.length);
  for(let i=0;i<19;i++)check(end(i)>end(i-1)&&end(i)-end(i-1)<=(i===0?16*n:n));
  let read=116;
  function get(i){
    const bytes=page.subarray(end(i-1),end(i));
    read+=bytes.length;
    return bytes;
  }
  const s=unpack(get(1),n,bank.s);
  for(let i=0;i<n;i++)s[i]+=page[76+Math.floor(i*32/n)];
  const u=unpack(get(0),n*16,bank.u,ranks(s));
  const column=k=>unpack(get(3+k),n,bank.d[(page[108+(k>>1)]>>(4*(k&1)))&15]);
  return {u,s,column,downScale:()=>unpack(get(2),n,bank.t),bytes:()=>read};
}
export function restore(page,n,bank){
  const r=reader(page,n,bank),d=new Uint8Array(n*16);
  for(let k=0;k<16;k++){
    const c=r.column(k);
    for(let j=0;j<n;j++)d[j*16+k]=c[j];
  }
  return [r.u,r.s,d,r.downScale()];
}
export function select(page,bank,x,y){
  const n=x.length,r=reader(page,n,bank),{s,u}=r,h=new Float64Array(32);
  check(y.length===n&&!s.includes(255));
  let mask=0,raw=n*17,pairs=0,active=0;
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
    const t=r.downScale(),acc=new Float64Array(n);
    check(!t.includes(255));
    raw+=n;
    for(let k=0;k<16;k++){
      const a=h[k*2],b=h[k*2+1];
      if(a===0&&b===0)continue;
      const column=r.column(k);
      mask|=1<<k;raw+=n;pairs++;
      for(let j=0;j<n;j++){
        const c=column[j],z=scale[t[j]];
        acc[j]+=fp4[c&15]*z*a;
        acc[j]+=fp4[c>>4]*z*b;
      }
    }
    for(let j=0;j<n;j++)y[j]+=acc[j];
  }
  return {read:r.bytes(),raw,active,pairs,mask};
}
