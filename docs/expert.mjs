// A page pairs 32 up rows with the corresponding down columns.
// Both are stored output-major. Tables are shared across experts.
const L=2**23, M=4096;
export const fp4=[0,.5,1,1.5,2,3,4,6,-0,-.5,-1,-1.5,-2,-3,-4,-6];
function check(ok){if(!ok)throw Error('Invalid expert page');}

export function distribution(counts){
  check(counts.length===256 && counts.every(x=>Number.isSafeInteger(x)&&x>=0));
  const total=counts.reduce((a,b)=>a+b,0);
  check(total>0 && Number.isSafeInteger(total));
  const freq=Array.from(counts,n=>1+Math.floor(n*(M-256)/total));
  let left=M-freq.reduce((a,b)=>a+b,0);
  const order=Array.from(freq.keys()).sort((a,b)=>
    (counts[b]*(M-256)/total-freq[b])-(counts[a]*(M-256)/total-freq[a]));
  for(let i=0;i<left;i++)freq[order[i]]++;
  return freq;
}

export function table(freq){
  const base=new Uint16Array(256),symbol=new Uint8Array(M);
  check(freq.length===256 && freq.every(n=>Number.isInteger(n)&&n>0&&n<M));
  let offset=0;
  for(let i=0;i<256;i++){
    base[i]=offset;
    symbol.fill(i,offset,offset+freq[i]);
    offset+=freq[i];
  }
  check(offset===M);
  return {base,symbol,freq:Uint16Array.from(freq)};
}

// Byte-renormalized range asymmetric numeral system. A page can always
// fall back to raw bytes. Equal stored length signals raw mode.
export function encode(data,{freq,base}){
  const out=new Uint8Array(data.length);
  let state=L,p=out.length;
  for(let i=data.length-1;i>=0;i--){
    const c=data[i], f=freq[c];
    while(state>=524288*f){
      if(p<=5)return data.slice();
      out[--p]=state&255;
      state>>>=8;
    }
    state=Math.floor(state/f)*M+base[c]+state%f;
  }
  if(p<=4)return data.slice();
  new DataView(out.buffer).setUint32(p-4,state,true);
  return out.slice(p-4);
}

export function decode(data,n,{freq,base,symbol}){
  check(Number.isInteger(n)&&n>0&&n<=131072 && data.length<=n);
  if(data.length===n)return data.slice();
  check(data.length>=4);
  const out=new Uint8Array(n);
  let state=new DataView(data.buffer,data.byteOffset,4).getUint32(0,true),p=4;
  check(state>=L&&state<2**31);
  for(let i=0;i<n;i++){
    const slot=state&4095,c=symbol[slot];
    out[i]=c;
    state=freq[c]*(state>>>12)+slot-base[c];
    while(state<L){
      check(p<data.length);
      state=state*256+data[p++];
    }
  }
  check(p===data.length && state===L);
  return out;
}

export function compress(parts,tables){
  check(parts.length===4&&tables.length===4);
  const slices=parts.map((a,i)=>encode(a,tables[i]));
  const out=new Uint8Array(slices.reduce((n,a)=>n+a.length,16));
  const view=new DataView(out.buffer);
  let p=16;
  for(let i=0;i<4;i++){
    view.setUint32(4*i,slices[i].length,true);
    out.set(slices[i],p);p+=slices[i].length;
  }
  return out;
}
export function restore(data,tables,width){
  check(data.length>=16 && Number.isInteger(width)&&width>0&&width<=8192&&width%32===0);
  const v=new DataView(data.buffer,data.byteOffset,16);
  let p=16;
  const parts=[16*width,width,16*width,width].map((n,i)=>{
    const size=v.getUint32(i*4,true);
    check(p+size<=data.length);
    const a=decode(data.subarray(p,p+size),n,tables[i]);
    p+=size;
    return a;
  });
  check(p===data.length);
  return parts;
}

// Four adjacent MXFP4 pairs occupy 2, 3 or 4 little-endian bytes.
function pack(src,bits,map){
  check([2,3,4].includes(bits)&&src.length%4===0);
  if(bits===4)return src;
  check(map.length===256 && map.every(i=>Number.isInteger(i)&&i>=0&&i<(1<<(2*bits))));
  const out=new Uint8Array(src.length/4*bits);
  for(let j=0,p=0;j<src.length;j+=4){
    const b=bits*2;
    const w=map[src[j]]|(map[src[j+1]]<<b)|(map[src[j+2]]<<(2*b))|(map[src[j+3]]<<(3*b));
    out[p++]=w; out[p++]=w>>8;
    if(bits===3)out[p++]=w>>16;
  }
  return out;
}
export function quantize(parts,books,up,down){
  const [u,s,d,t]=parts;
  check(s.length===t.length && s.length*16===u.length && u.length===d.length);
  const out=new Uint8Array(1+s.length*(2+4*(up+down)));
  out[0]=(up<<4)|down;
  let p=1;
  for(const a of [pack(u,up,books[0][up]?.map),s,pack(d,down,books[1][down]?.map),t]){
    out.set(a,p);p+=a.length;
  }
  return out;
}
export function unpackPage(data,books,width){
  const up=data[0]>>4,down=data[0]&15;
  check(width>=32&&width<=8192&&width%32===0&&data.length===1+width*(2+4*(up+down)));
  let p=1;
  function matrix(bits,book){
    check([2,3,4].includes(bits));
    const size=width*4*bits,buf=data.subarray(p,p+size);
    p+=size;
    if(bits===4)return buf;
    const pairs=book[bits].pairs;
    const b=2*bits,mask=(1<<b)-1;
    check(pairs.length===mask+1);
    const out=new Uint8Array(width*16);
    for(let i=0,j=0;i<size;i+=bits){
      let v=buf[i]|(buf[i+1]<<8);
      if(bits===3)v|=buf[i+2]<<16;
      for(let k=0;k<4;k++){out[j++]=pairs[v&mask];v>>>=b;}
    }
    return out;
  }
  function scale(){p+=width;return data.subarray(p-width,p);}
  return [matrix(up,books[0]),scale(),matrix(down,books[1]),scale()];
}

const scale=Float32Array.from({length:256},(_,i)=>2**(i-127));
function dot(packed,s,x,start,n){
  let sum=0;
  for(let i=0;i<n;i+=32){
    const a=scale[s[(start+i)>>5]];
    for(let j=i;j<i+32;j+=2){
      const byte=packed[(start+j)>>1];
      sum+=fp4[byte&15]*a*x[j];
      sum+=fp4[byte>>4]*a*x[j+1];
    }
  }
  return sum;
}
// Accumulate a page before discarding it. No dense float weight staging.
export function accumulate([u,s,d,t],x,y){
  const n=x.length;
  check(n>0&&n<=8192&&n%32===0&&y.length===n&&u.length===16*n&&d.length===16*n&&
        s.length===n&&t.length===n&&!s.includes(255)&&!t.includes(255));
  const h=new Float64Array(32);
  for(let j=0;j<32;j++){
    const v=Math.max(0,dot(u,s,x,j*n,n));
    h[j]=v*v;
  }
  for(let j=0;j<n;j++)y[j]+=dot(d,t,h,j*32,32);
  return h;
}
