// A tiny, deterministic self-test. Repeat a few in-memory slabs to exercise
// real matrix dimensions and stream boundaries without a multi-GB download.
import {sha} from './window-core.mjs';

export async function fixture(depth=3,positions=2,dual=false) {
  const blocks=[],files={},N=8192;
  const add=async (keys,values,count=1,kind=0)=>{
    const buf=new Uint8Array(values.buffer),hash=await sha(buf);
    const entry=[blocks.length,buf.length,hash,kind];
    blocks.push(buf);
    for(const key of keys)files[key]=Array(count).fill(entry);
  };
  const ones=new Float32Array(N).fill(1);
  const zeros=new Float32Array(N);
  const inputs=Float32Array.from({length:N*positions},(_,i)=>((i*23+7)%113-55)/32);
  await add(['emb'],inputs);
  const dense=new Uint8Array(15+393216);
  dense.set([113,114,115,116]);
  for(let i=0;i<262144;i++)dense[15+i]=(i*97+3)%251;
  dense.fill(0x32,15+262144);
  const plain=new Uint16Array(262144);
  for(let i=0;i<plain.length;i++){
    const sig=dense[15+i],exp=dense[2+(i%2)];
    plain[i]=((sig&128)<<8)|(exp<<7)|(sig&127);
  }
  // A single active neuron per 32-neuron group. Two distinct literal escapes.
  const page=new Uint8Array(6+4096+4224+2+4096);
  page[0]=1;page[5]=16;
  page.fill(0x21,6,4102);
  page[4102]=255;page[8326]=116;page[8327]=115;
  page.fill(0xa1,8328);
  const palette=Array.from({length:15},(_,i)=>114+i);
  for(let layer=0;layer<depth;layer++){
    const key=s=>layer+'.'+s, ff=s=>key('feed_forward.'+s);
    await add(['attention_norm.weight','ffn_norm.weight','post_attention_norm.weight',
      'post_ffn_norm.weight'].map(key),ones);
    await add(['post_attention_residual.scale','post_ffn_residual.scale'].map(key),zeros);
    await add(['attention.q_norm.weight','attention.k_norm.weight'].map(key),ones.slice(0,128));
    await add([key('attention.wqkv.weight')],dense,320,1);
    await add([key('attention.wo.weight')],dense,256,1);
    if(layer===0){
      await add([ff('up.weight'),ff('down.weight')],dense,1024,1);
    }else{
      await add([ff('gate_kernel')],dense,8,1);
      await add([ff('router_bias')],Float32Array.from({length:256},(_,i)=>i<8?2:0));
      await add([ff('shared_up_proj'),ff('shared_down_proj')],dense,256,1);
      await add([ff('shared_expert_output_norm.scale'),...Array.from({length:8},(_,i)=>
        ff('expert_output_norm.scale'+i))],ones);
      await add(Array.from({length:8},(_,i)=>key('e'+i)),page,128,2);
    }
  }
  if(dual){
    for(const [name,list] of Object.entries(files)){
      if(list[0][3]===1)await add([name+'.raw'],plain,list.length);
    }
  }
  const palettes=Object.fromEntries(Array.from({length:depth-1},(_,i)=>[i+1,palette]));
  return {files,ids:Array.from({length:positions},(_,i)=>i),palettes,depth,dual,
    file:{slice(i){return {arrayBuffer:()=>blocks[i].buffer};}}};
}
