// TinyStories SparseTransformer M=8 K=8. Direct, hash-pinned float views into
// uncompressed ZIP records. Never deserialize or execute the checkpoint's pickle.
const ST = ['https://huggingface.co/AntonKorznikov/SparseTransformer/resolve/8aa3b870354f1decc3c533466978aeaaf8471f42/main_mlp_mult_8_K_8/ckpt_iter300000.pt',129239920,'7a909616ba8dd4dbc6827bb88fedf1f298e6da3edd3f1672ddcf49ae58d9f0d3'];
const GPT = ['https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json',1355256,'8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6'];
const offsets = [[10432, 12865792], [51473728, 256], [51474880, 196608], [52261440, 768], [52264640, 65536], [52526912, 256], [52528064, 256], [52529216, 524288], [54626496, 2048], [54634816, 524288], [56732096, 256], [56733248, 256], [56734400, 196608], [57520960, 768], [57524160, 65536], [57786432, 256], [57787584, 256], [57788736, 524288], [59886016, 2048], [59894336, 524288], [61991616, 256], [61992768, 256], [61993920, 196608], [62780480, 768], [62783680, 65536], [63045952, 256], [63047104, 256], [63048256, 524288], [65145536, 2048], [65153856, 524288], [67251136, 256], [67252288, 256], [67253440, 196608], [68040000, 768], [68043200, 65536], [68305472, 256], [68306624, 256], [68307776, 524288], [70405056, 2048], [70413376, 524288], [72510656, 256], [72511808, 256], [72512960, 196608], [73299520, 768], [73302720, 65536], [73564992, 256], [73566144, 256], [73567296, 524288], [75664576, 2048], [75672896, 524288], [77770176, 256], [77771328, 256], [77772480, 12865792]];
const vec = n=>new Float32Array(n);
let weights, vocab, keys, ranks, encodeByte, decodeByte;
async function download([url,length,hash],progress) {
  const r=await fetch(url,{credentials:'omit',referrerPolicy:'no-referrer'});
  if(!r.ok) throw Error('Model download failed ('+r.status+'). Please retry.');
  const bytes=new Uint8Array(length), reader=r.body.getReader();
  let total=0;
  while(true){
    const {done,value}=await reader.read();
    if(done)break;
    if(total+value.length>length){await reader.cancel();throw Error('Unexpected model size');}
    bytes.set(value,total); total+=value.length; progress(total);
  }
  const digest=new Uint8Array(await crypto.subtle.digest('SHA-256',bytes));
  if(total!==length || Array.from(digest,x=>x.toString(16).padStart(2,'0')).join('')!==hash)
    throw Error('File integrity check failed. Please retry.');
  return bytes.buffer;
}
async function load(progress){
  if(weights)return;
  const tokenizer=JSON.parse(new TextDecoder().decode(await download(GPT,()=>{})));
  const buffer=await download(ST,progress);
  vocab=tokenizer.model.vocab;
  keys=[]; for(const [key,n] of Object.entries(vocab))keys[n]=key;
  ranks=new Map(tokenizer.model.merges.map((pair,i)=>[pair,i]));
  encodeByte=[]; decodeByte=new Map();
  let extra=256;
  for(let i=0;i<256;i++){
    const c=String.fromCharCode((i>=33&&i<=126)||(i>=161&&i<=172)||i>=174 ? i:extra++);
    encodeByte.push(c);decodeByte.set(c,i);
  }
  weights=offsets.map(([start,n])=>new Float32Array(buffer,start,n));
}

function encode(text){
  const tokens=[], encoder=new TextEncoder();
  for(const [part] of text.matchAll(/'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu)){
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
function norm(x,scale){
  let ss=0; for(let i=0;i<x.length;i++)ss+=x[i]*x[i];
  const inv=1/Math.sqrt(ss/x.length+1e-6);
  return x.map((a,i)=>a*inv*scale[i]);
}
function linear(x,index){
  const w=weights[index], bias=weights[index+1], n=x.length, out=vec(w.length/n);
  for(let i=0,k=0;i<out.length;i++){
    let v=bias?bias[i]:0;
    for(let j=0;j<n;j++)v+=x[j]*w[k++];
    out[i]=v;
  }
  return out;
}
function attention(x,index,cache){
  const qkv=linear(x,index), position=cache.length;
  for(let offset=0;offset<512;offset+=32){
    for(let i=0;i<16;i++){
      const angle=position*10000**(-i/16), c=Math.cos(angle), s=Math.sin(angle);
      const a=offset+i,b=a+16,u=qkv[a],v=qkv[b];
      qkv[a]=u*c-v*s;qkv[b]=v*c+u*s;
    }
  }
  cache.push(qkv);
  const result=vec(256), scores=vec(cache.length);
  for(let h=0;h<256;h+=32){
    let max=-Infinity;
    for(let t=0;t<cache.length;t++){
      let dot=0;
      for(let d=h;d<h+32;d++)dot+=qkv[d]*cache[t][256+d];
      scores[t]=dot/Math.sqrt(32);max=Math.max(max,scores[t]);
    }
    let sum=0;
    for(let t=0;t<cache.length;t++)sum+=scores[t]=Math.exp(scores[t]-max);
    for(let d=h;d<h+32;d++){
      let val=0;
      for(let t=0;t<cache.length;t++)val+=scores[t]*cache[t][512+d];
      result[d]=val/sum;
    }
  }
  return linear(result,index+2);
}
function feed(x,index,verify){
  const a=linear(x,index), live=[];
  for(let j=0;j<a.length;j++){
    if(a[j]<=0 || (live.length===8&&a[j]<=a[live[7]]))continue;
    let i=0;while(i<live.length&&a[live[i]]>=a[j])i++;
    live.splice(i,0,j);if(live.length>8)live.pop();
  }
  live.sort((a,b)=>a-b);
  const w=weights[index+2], bias=weights[index+3], y=vec(256);
  for(let i=0;i<256;i++){
    let s=bias[i];
    for(let k=0;k<live.length;k++)s+=w[i*2048+live[k]]*a[live[k]];
    y[i]=s;
  }
  if(verify){
    const full=vec(2048);
    for(const j of live)full[j]=a[j];
    const ref=linear(full,index+2);
    for(let i=0;i<256;i++)if(ref[i]!==y[i])throw Error('Dense projection mismatch');
  }
  return {live,y};
}
function step(id,caches,verify,head){
  const x=weights[0].slice(id*256,(id+1)*256), trace=[];
  for(let layer=0;layer<5;layer++){
    const i=layer*10+1, att=attention(norm(x,weights[i]),i+1,caches[layer]);
    for(let j=0;j<x.length;j++)x[j]+=att[j];
    const {live,y}=feed(norm(x,weights[i+5]),i+6,verify);
    trace.push(live);
    for(let j=0;j<x.length;j++)x[j]+=y[j];
  }
  let next=0;
  if(head){
    const logits=linear(norm(x,weights[51]),52);
    for(let i=1;i<logits.length;i++)if(logits[i]>logits[next])next=i;
  }
  return {next,trace};
}
self.onmessage=async ({data})=>{
  try{
    const {prompt,count,verify}=data;
    if(!prompt.trim()||prompt.length>500||!Number.isInteger(count)||count<1||count>96)throw Error('Check prompt and length');
    await load(bytes=>postMessage({type:'load',bytes}));
    const input=encode(prompt);
    if(input.length+count>256)throw Error('Use a shorter prompt. Context is 256 tokens.');
    const caches=Array.from({length:5},()=>[]), output=[];
    postMessage({type:'ready',input});
    const start=performance.now();
    for(let t=0;t<input.length+count-1;t++){
      const head=t>=input.length-1, id=t<input.length?input[t]:output.at(-1);
      const {next,trace}=step(id,caches,verify,head);
      if(head && next!==50256)output.push(next);
      postMessage({type:'step',trace,token:decode([id]),output,text:decode(output),ms:performance.now()-start});
      if(head&&next===50256)break;
    }
    postMessage({type:'done'});
  }catch(e){postMessage({type:'error',message:e.message});}
};
