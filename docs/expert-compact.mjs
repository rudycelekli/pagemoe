// Private fixed-shape layout for Ergo MXFP4, 32 neurons by 8192 channels.
// Never drop a neuron on the basis of calibration, frequency or a threshold.
const N=8192;
export const pageBytes=34*N;
function check(ok){if(!ok)throw Error('Invalid MXFP4 projection');}
export function splitPage(raw){
  check(raw instanceof Uint8Array&&raw.length===pageBytes);
  return [raw.subarray(0,N*16),raw.subarray(N*16,N*17),raw.subarray(N*17,N*33),raw.subarray(N*33)];
}
function validate([u,s,d,t]){
  check(u.length===16*N&&s.length===N&&d.length===16*N&&t.length===N&&!s.includes(255)&&!t.includes(255));
}
export function compactPage(parts,drop=true,sparse=true){
  validate(parts);
  const [u,s,d,t]=parts;
  const counts=new Uint16Array(32);
  for(let i=0;i<d.length;i++){
    const j=(i&15)*2,c=d[i];
    counts[j]+=Number((c&7)!==0);
    counts[j+1]+=Number((c&112)!==0);
  }
  const kept=[],sizes=[];
  let mask=0;
  for(let j=0;j<32;j++){
    if(drop&&counts[j]===0)continue;
    mask|=1<<j;
    kept.push(j);
    sizes.push(sparse?Math.min(N/2,N/8+Math.ceil(counts[j]/2)):N/2);
  }
  const n=kept.length,header=4+2*n,scales=header+n*N/2;
  const out=new Uint8Array(scales+n*N/32+(n?N:0)+sizes.reduce((a,b)=>a+b,0));
  const v=new DataView(out.buffer);
  v.setUint32(0,mask,true);
  if(n)out.set(t,scales+n*N/32);
  let pos=scales+n*N/32+(n?N:0);
  for(let r=0;r<n;r++){
    const j=kept[r],half=j>>1,shift=(j&1)*4;
    v.setUint16(4+2*r,sizes[r],true);
    out.set(u.subarray(j*N/2,(j+1)*N/2),header+r*N/2);
    out.set(s.subarray(j*N/32,(j+1)*N/32),scales+r*N/32);
    if(sizes[r]===N/2){
      for(let i=0;i<N;i+=2){
        const at=16*i+half;
        out[pos+i/2]=((d[at]>>shift)&15)|((d[at+16]>>shift)<<4);
      }
    }else{
      let h=0;
      for(let i=0;i<N;i++){
        const code=(d[16*i+half]>>shift)&15;
        if((code&7)===0)continue;
        out[pos+(i>>3)]|=1<<(i&7);
        out[pos+N/8+(h>>1)]|=code<<((h&1)*4);
        h++;
      }
      check(h===counts[j]);
    }
    pos+=sizes[r];
  }
  check(pos===out.length);
  return {out,removed:32-n,sparse:sizes.filter(x=>x<N/2).length};
}

export function compile(raw,mode){
  check(['raw','column','prune','compact'].includes(mode));
  check(raw instanceof Uint8Array&&raw.length>0&&raw.length%pageBytes===0&&raw.length<=128*pageBytes);
  let bytes=0,removed=0,sparse=0;
  const pages=[];
  for(let i=0;i<raw.length;i+=pageBytes){
    const page=raw.subarray(i,i+pageBytes),parts=splitPage(page);
    if(mode==='raw'){validate(parts);pages.push(page);bytes+=page.length;continue;}
    const p=compactPage(parts,mode!=='column',mode==='compact');
    bytes+=p.out.length;removed+=p.removed;sparse+=p.sparse;
    pages.push(p.out);
  }
  return {pages,bytes,removed,sparse,mode};
}

// Instance owns just one compiled expert. The caller can release the source
// and temporary pages after this copy. Only internal, validated pages enter Wasm.
export function engine(module,layout,variant=layout.mode){
  const w=new WebAssembly.Instance(module).exports;
  const ptr=w.init(layout.bytes);
  const data=new Uint8Array(w.memory.buffer,ptr,layout.bytes);
  let p=0;
  for(const page of layout.pages){data.set(page,p);p+=page.length;}
  check(p===data.length);
  const input=new Float32Array(w.memory.buffer,w.input(),N);
  const output=new Float64Array(w.memory.buffer,w.output(),N);
  const mode={raw:0,column:1,prune:1,compact:1,rawLate:2,late:3,paired:4}[variant];
  check(Number.isInteger(mode)&&(layout.mode==='raw')===(mode===0||mode===2));
  return {memory:w.memory.buffer.byteLength,run(x){
    check(x instanceof Float32Array&&x.length===N&&x.every(Number.isFinite));
    input.set(x);
    const read=w.project(mode);
    return {read,active:w.active(),y:output.slice()};
  }};
}
