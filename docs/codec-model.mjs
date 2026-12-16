// SmolLM2 135M only. Every matrix has a fixed layout. No executable model metadata.
export const base='https://huggingface.co/mlx-community/SmolLM2-135M-Instruct-8bit/resolve/0f0d9b8218915bc34d401e1a340b8c049d300d5e/';
export const source=[
  ['model.safetensors',143030401,'ec569c771e56424636be99625aba9031abc525a68a5f4ab16d678eca96fef12c'],
  ['tokenizer.json',3522656,'7d27c493c729a66ecefc837280b05d948b1ed50d130eebdbf911b1b36cf38ed7']
];
export async function hash(bytes){
  return Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),x=>x.toString(16).padStart(2,'0')).join('');
}
export async function verify(buf,[name,size,digest]){
  if(buf.byteLength!==size||await hash(buf)!==digest)throw Error(name+' failed verification');
}
const vec=n=>new Float32Array(n);
const half=Float32Array.from({length:65536},(_,h)=>{
  const exp=(h>>10)&31, frac=h&1023;
  return (h&32768?-1:1)*(exp?(1024+frac)*2**(exp-25):frac*2**-24);
});
const prefix='system\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face';
function tokenizer(bytes){
  const {vocab,merges}=JSON.parse(new TextDecoder().decode(bytes)).model;
  const keys=[], encodeByte=[], decodeByte=new Map();
  for(const [k,id] of Object.entries(vocab))keys[id]=k;
  const ranks=new Map(merges.map(([l,r],i)=>[l+' '+r,i]));
  let extra=256;
  for(let i=0;i<256;i++){
    const c=String.fromCharCode((i>=33&&i<=126)||(i>=161&&i<=172)||i>=174?i:extra++);
    encodeByte.push(c);decodeByte.set(c,i);
  }
  function encode(text){
    const tokens=[], encoder=new TextEncoder();
    for(const [part] of text.split(/(\p{N})/u).flatMap(t=>[...t.matchAll(/'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu)])){
      let seq=Array.from(encoder.encode(part),b=>encodeByte[b]);
      while(seq.length>1){
        let best=Infinity, left,right;
        for(let i=1;i<seq.length;i++){
          const rank=ranks.get(seq[i-1]+' '+seq[i]);
          if(rank<best){best=rank;left=seq[i-1];right=seq[i];}
        }
        if(best===Infinity)break;
        const next=[];
        for(let i=0;i<seq.length;i++){
          if(seq[i]===left&&seq[i+1]===right){next.push(left+right);i++;}
          else next.push(seq[i]);
        }
        seq=next;
      }
      for(const piece of seq)tokens.push(vocab[piece]);
    }
    return tokens;
  }
  function decode(ids){
    return new TextDecoder().decode(Uint8Array.from(ids.map(id=>keys[id]).join(''),c=>decodeByte.get(c)));
  }
  const head=[1,...encode(prefix),2,...encode('\n'),1];
  return {decode, head, ids(prompt){
    if(!prompt.trim()||prompt.length>500||prompt.includes('<|'))throw Error('Use plain text up to 500 characters.');
    return [...head,...encode('user\n'+prompt),2,...encode('\n'),1,...encode('assistant\n')];
  }};
}

export function layout(bits,mode){
  if(![2,3,4,8].includes(bits)||![0,1].includes(mode))throw Error('Invalid format');
  const stride=bits===8?68:8*bits+2, tensors=[];
  let size=0;
  function tensor(key,rows=576,n=0){
    const length=n?rows*n/64*stride:rows*2;
    const t={key,off:size,length,n,rows};
    tensors.push(t);size+=length;
    return t;
  }
  const embed=tensor('model.embed_tokens',49152,576);
  const layers=Array.from({length:30},(_,i)=>{
    const p='model.layers.'+i+'.';
    const att=(c,r)=>tensor(p+'self_attn.'+c+'_proj',r,576);
    const mlp=(c,r,n)=>tensor(p+'mlp.'+c+'_proj',r,n);
    return {pre:tensor(p+'input_layernorm'),q:att('q',576),k:att('k',192),v:att('v',192),
      o:att('o',576),post:tensor(p+'post_attention_layernorm'),
      gate:mlp('gate',1536,576),up:mlp('up',1536,576),down:mlp('down',576,1536)};
  });
  const final=tensor('model.norm');
  return {embed,layers,final,tensors,size,stride,bits,mode};
}

function convert(buf,plan,w,data,x,progress){
  const {stride,bits,mode}=plan;
  const base=8+new DataView(buf).getUint32(0,true);
  const header=JSON.parse(new TextDecoder().decode(new Uint8Array(buf,8,base-8)));
  const start=k=>base+header[k].data_offsets[0];
  for(const {key,off,n,rows,length} of plan.tensors){
    const a=start(key+'.weight');
    if(!n){data.set(new Uint8Array(buf,a,length),off);continue;}
    const src=new Uint8Array(buf,a,n*rows);
    // This MLX header ends at an odd byte offset. Copy only the small scale arrays.
    const halves=k=>new Uint16Array(buf.slice(start(k),start(k)+n*rows/32));
    const s=halves(key+'.scales'),t=halves(key+'.biases');
    for(let j=0;j<s.length;j++){
      const p=off+j*stride;
      if(bits===8){
        data[p]=s[j]; data[p+1]=s[j]>>8; data[p+2]=t[j]; data[p+3]=t[j]>>8;
        data.set(src.subarray(j*64,j*64+64),p+4);
      }else{
        const scale=half[s[j]],bias=half[t[j]],i=(j%1024)*64;
        for(let k=0;k<64;k++)x[i+k]=src[j*64+k]*scale+bias;
        if(i===65472||j+1===s.length)w.pack(p-i/64*stride,i+64,bits,mode);
      }
      if(j%32768===0)progress(p/plan.size);
    }
  }
}

function norm(x,t){
  let ss=0;
  for(const v of x)ss+=v*v;
  const r=1/Math.sqrt(ss/x.length+1e-5);
  return x.map((v,i)=>v*r*t.values[i]);
}
function rope(x,pos){
  for(let i=0;i<32;i++){
    const a=pos*100000**(-i/32),c=Math.cos(a),s=Math.sin(a);
    for(let j=i;j<x.length;j+=64){
      const u=x[j],v=x[j+32];
      x[j]=u*c-v*s; x[j+32]=v*c+u*s;
    }
  }
  return x;
}
function attend(q,keys,values,pos){
  const result=vec(576), scores=vec(pos+1);
  for(let h=0;h<9;h++){
    const qi=h*64,ki=Math.floor(h/3)*64;
    let max=-Infinity,sum=0;
    for(let t=0;t<=pos;t++){
      let dot=0;
      for(let j=0;j<64;j++)dot+=q[qi+j]*keys[t*192+ki+j];
      scores[t]=dot/8; max=Math.max(max,scores[t]);
    }
    for(let t=0;t<=pos;t++)sum+=scores[t]=Math.exp(scores[t]-max);
    for(let t=0;t<=pos;t++){
      const a=scores[t]/sum;
      for(let j=0;j<64;j++)result[qi+j]+=a*values[t*192+ki+j];
    }
  }
  return result;
}

export async function create(wasm,tokenBytes,bits,mode,{sourceBuffer,packed},progress=()=>{}){
  await verify(tokenBytes,source[1]);
  const tok=tokenizer(tokenBytes), plan=layout(bits,mode);
  const {instance:{exports:w}}=await WebAssembly.instantiate(wasm);
  const ptr=w.init(plan.size);
  const data=new Uint8Array(w.memory.buffer,ptr,plan.size);
  const x=new Float32Array(w.memory.buffer,w.input(),65536);
  const y=new Float32Array(w.memory.buffer,w.output(),65536);
  if(sourceBuffer){
    await verify(sourceBuffer,source[0]);
    convert(sourceBuffer,plan,w,data,x,progress);
  }else{
    if(packed?.length!==plan.size)throw Error('Wrong payload length');
    data.set(packed);
  }
  for(const t of plan.tensors)if(!t.n)
    t.values=Float32Array.from(new Uint16Array(data.buffer,ptr+t.off,t.rows),h=>half[h]);
  function linear(t,input){
    x.set(input);
    w.apply(t.off,t.n,t.rows,bits,mode);
    return y.slice(0,t.rows);
  }
  const maxLength=192;
  for(const l of plan.layers){l.keys=vec(maxLength*192);l.values=vec(maxLength*192);}
  function step(id,pos,predict){
    w.apply(plan.embed.off+id*576/64*plan.stride,576,0,bits,mode);
    const h=y.slice(0,576);
    for(const l of plan.layers){
      const a=norm(h,l.pre),q=rope(linear(l.q,a),pos);
      l.keys.set(rope(linear(l.k,a),pos),pos*192);
      l.values.set(linear(l.v,a),pos*192);
      const out=linear(l.o,attend(q,l.keys,l.values,pos));
      for(let i=0;i<576;i++)h[i]+=out[i];
      const m=norm(h,l.post),g=linear(l.gate,m),up=linear(l.up,m);
      for(let j=0;j<g.length;j++)g[j]=g[j]*up[j]/(1+Math.exp(-g[j]));
      const d=linear(l.down,g);
      for(let i=0;i<576;i++)h[i]+=d[i];
    }
    if(predict)return linear(plan.embed,norm(h,plan.final));
  }
  let ready=false;
  function generate(prompt,count,forced=null,stream=()=>{}){
    const start=performance.now(),ids=tok.ids(prompt),cached=ready?tok.head.length:0;
    if(!Number.isInteger(count)||count<1||count>64||ids.length+count>maxLength)
      throw Error('Shorten the prompt. The total limit is 192 tokens.');
    const tokens=[],nll=[],times=[];
    let pos=cached;
    for(;pos<ids.length-1;pos++)step(ids[pos],pos,false);
    ready=true;
    let id=ids[pos];
    for(let i=0;i<count;i++){
      const logits=step(id,pos++,true);
      let best=0;
      for(let j=1;j<logits.length;j++)if(logits[j]>logits[best])best=j;
      id=forced?forced[i]:best;
      if(!Number.isInteger(id)||id<0||id>=logits.length)throw Error('Bad token');
      let sum=0;
      for(const v of logits)sum+=Math.exp(v-logits[best]);
      if(!Number.isFinite(sum))throw Error('Nonfinite prediction');
      nll.push(Math.log(sum)+logits[best]-logits[id]);
      times.push(performance.now()-start);
      tokens.push(best);
      if(!forced&&best===2)break;
      if(!forced)stream(tok.decode(tokens),times);
    }
    return {tokens,nll,times,ids,cached,text:tok.decode(tokens.filter(i=>i!==2))};
  }
  return {generate,data};
}
