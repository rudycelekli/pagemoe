const url='https://huggingface.co/Amazon-FMR/Ergo/resolve/6c3135eb42c8ef2ae46eb693e1a503f57432ff26/model-00003-of-00065.safetensors';
const width=8192;
export async function range([start,size,hash]){
  if(!Number.isSafeInteger(start)||start<0||!Number.isInteger(size)||size<1||size>16777216)
    throw Error('Invalid range');
  const end=start+size-1;
  const r=await fetch(url,{headers:{Range:'bytes='+start+'-'+end},credentials:'omit',referrerPolicy:'no-referrer'});
  if(r.status!==206||r.headers.get('Content-Range')!=='bytes '+start+'-'+end+'/9711093768'){
    await r.body?.cancel();
    throw Error('The source did not serve the requested range. No full shard will be loaded.');
  }
  const reader=r.body.getReader(),bytes=new Uint8Array(size);
  let p=0;
  while(true){
    const {done,value}=await reader.read();
    if(done)break;
    if(p+value.length>size){await reader.cancel();throw Error('Oversize response');}
    bytes.set(value,p);p+=value.length;
  }
  const digest=Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',bytes)),v=>v.toString(16).padStart(2,'0')).join('');
  if(p!==size||digest!==hash)throw Error('Expert verification failed.');
  return bytes;
}
export function probe(seed){
  return Float32Array.from({length:width},()=>{
    seed=(Math.imul(seed,1664525)+1013904223)>>>0;
    return seed/2147483648-1;
  });
}
export function page([u,s,d,t],i){
  const down=new Uint8Array(16*width),exp=new Uint8Array(width);
  for(let j=0;j<width;j++){
    const p=(128*j+i)*16;
    down.set(d.subarray(p,p+16),j*16);
    exp[j]=t[j*128+i];
  }
  return [u.subarray(i*16*width,(i+1)*16*width),s.subarray(i*width,(i+1)*width),down,exp];
}
