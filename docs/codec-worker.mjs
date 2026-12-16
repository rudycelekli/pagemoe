import {create,layout,source,base,hash,verify} from './codec-model.mjs';
import {digests} from './codec-hashes.mjs';

let model,tokenizer,format;
function status(text){postMessage({status:text});}

async function read([name,size],files){
  if(files.length){
    const f=files.find(f=>f.size===size);
    if(!f)throw Error('Select both pinned files, or one saved .pmq file.');
    return f.arrayBuffer();
  }
  const response=await fetch(base+name,{credentials:'omit',referrerPolicy:'no-referrer'});
  if(!response.ok)throw Error('Download failed. Retry or choose local files.');
  const reader=response.body.getReader(),data=new Uint8Array(size);
  let n=0,previous=-1;
  while(true){
    const {done,value}=await reader.read();
    if(done)break;
    if(value.length+n>size){await reader.cancel();throw Error('Unexpected download size');}
    data.set(value,n); n+=value.length;
    const percent=Math.floor(100*n/size);
    if(previous!==percent)status(name+' · '+percent+'%');
    previous=percent;
  }
  if(n!==size)throw Error('Incomplete download');
  return data.buffer;
}
async function load(key,files){
  if(!Object.hasOwn(digests,key))throw Error('Unknown format');
  const [bits,method]=key.split('-').map(Number);
  const mode=method===2?1:method;
  const plan=layout(bits,mode);
  const start=performance.now();
  const wasm=await (await fetch(method===2?'codec-half.wasm':'codec.wasm')).arrayBuffer();
  let input;
  if(files.length===1){
    const file=files[0],split=8+source[1][1];
    if(file.size!==split+plan.size)throw Error('File size does not match this format.');
    status('Checking local archive…');
    const bytes=await file.arrayBuffer();
    if(new TextDecoder().decode(new Uint8Array(bytes,0,8))!=='PMQ1/'+key)
      throw Error('Wrong archive format. Select the original precision and method.');
    tokenizer=bytes.slice(8,split);
    const packed=new Uint8Array(bytes,split);
    await verify(packed,['Packed weights',plan.size,digests[key]]);
    input={packed};
  }else{
    if(files.length>2)throw Error('Select only the two model files.');
    status('Loading SmolLM2…');
    tokenizer=await read(source[1],files);
    input={sourceBuffer:await read(source[0],files)};
  }
  const candidate=await create(wasm,tokenizer,bits,mode,input,f=>status('Packing weights · '+Math.floor(f*100)+'%'));
  if(await hash(candidate.data)!==digests[key])throw Error('Unexpected model digest. Check the file version.');
  model=candidate;format=key;
  postMessage({loaded:key,bytes:model.data.length,loadMs:performance.now()-start});
}
self.onmessage=async ({data})=>{
  try{
    if(data.load){await load(data.load,data.files);return;}
    if(!model)throw Error('Load the model first.');
    if(data.save){
      const blob=new Blob(['PMQ1/'+format,tokenizer,model.data],{type:'application/octet-stream'});
      postMessage({blob,format}); return;
    }
    const result=model.generate(data.prompt,data.count,null,(text,times)=>postMessage({text,times}));
    postMessage({result});
  }catch(err){postMessage({error:err.message});}
};
