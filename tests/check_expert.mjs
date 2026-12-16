import assert from 'node:assert/strict';
import {table,distribution,encode,decode,restore,compress,quantize,unpackPage,accumulate,fp4} from '../docs/expert.mjs';

let seed=190;
function random(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed>>>24;}
const skew=table(distribution(Array.from({length:256},(_,i)=>i===0?99999:1)));
for(const n of [1,4,5,4096,131072]){
  for(const arr of [new Uint8Array(n),Uint8Array.from({length:n},random),
    Uint8Array.from({length:n},()=>random()<250?0:random())]){
    const data=encode(arr,skew);
    assert.ok(data.length<=n);
    assert.deepEqual(decode(data,n,skew),arr);
    if(data.length<n)assert.throws(()=>decode(data.slice(1),n,skew));
  }
}
assert.throws(()=>distribution(Array(256).fill(0)));
assert.throws(()=>table(Array(256).fill(0)));
const n=64,x=Float64Array.from({length:n},()=>random()/64-2);
const raw=[16*n,n,16*n,n].map((length,i)=>Uint8Array.from({length},()=>i%2?125+random()%3:random()));
const tables=Array(4).fill(skew);
const exact=compress(raw,tables);
assert.deepEqual(restore(exact,tables,n),raw);
assert.throws(()=>restore(exact.subarray(1),tables,n));
const books=[0,1].map(direction=>Object.fromEntries([2,3].map(b=>[b,{
  map:Array.from({length:256},(_,i)=>(i+direction)%(4**b)),
  pairs:Array.from({length:4**b},(_,i)=>(i*53+direction)%256)
}])));
for(const a of [2,3,4])for(const b of [2,3,4]){
  const encoded=quantize(raw,books,a,b);
  assert.equal(encoded.length,1+n*(2+4*(a+b)));
  const result=unpackPage(encoded,books,n);
  for(const [k,bits] of [[0,a],[1,b]]){
    const book=books[k][bits];
    assert.deepEqual(result[k*2],raw[k*2].map(v=>bits===4?v:book.pairs[book.map[v]]));
    assert.deepEqual(result[2*k+1],raw[2*k+1]);
  }
  assert.throws(()=>unpackPage(encoded.slice(1),books,n));
}
function dot(w,s,v,row){
  let sum=0;
  for(let j=0;j<v.length;j++){
    const i=row*v.length+j;
    sum+=v[j]*fp4[(w[i>>1]>>(4*(i&1)))&15]*2**(s[i>>5]-127);
  }
  return sum;
}
const y=new Float64Array(n);
const h=accumulate(raw,x,y);
for(let i=0;i<32;i++)assert.equal(h[i],Math.max(dot(raw[0],raw[1],x,i),0)**2);
for(let i=0;i<n;i++)assert.equal(y[i],dot(raw[2],raw[3],h,i));

import {indexPage,select} from '../docs/expert-select.mjs';
import {book,allocate} from '../docs/expert-live.mjs';
const counts=Array.from({length:256},()=>1+random());
for(const b of [2,3]){
  const c=book(counts,b);
  assert.equal(c.pairs.length,4**b);
  assert.ok(c.map.every(i=>i<4**b));
}
assert.deepEqual(allocate([[0,1,5,4,2,7,1,1,1],[4,1,4,1,1,2,3,3,0]]),[[2,2],[4,4]]);
const contexts=[Array(16).fill(skew),skew,Array(16).fill(skew),skew];
const indexed=indexPage(raw,contexts);
for(const z of [x,new Float64Array(n)]){
  const dense=new Float64Array(n),result=new Float64Array(n);
  accumulate(raw,z,dense);
  const r=select(indexed,contexts,z,result);
  assert.deepEqual(result,dense);
  assert.ok(r.read<=indexed.length);
  if(z!==x)assert.equal(r.raw,17*n);
}
assert.throws(()=>select(indexed.slice(2),contexts,x,new Float64Array(n)));

import * as bank from '../docs/expert-bank.mjs';
const trainer=bank.trainer();
const zeros=raw.map(a=>new Uint8Array(a.length));
for(const p of [raw,zeros])trainer.observe(...p);
const shared=trainer.finish();
for(const p of [raw,zeros]){
  const page=bank.indexPage(p,shared);
  assert.deepEqual(bank.restore(page,n,shared),p);
  const expected=new Float64Array(n),result=new Float64Array(n);
  accumulate(p,x,expected);
  const {read}=bank.select(page,shared,x,result);
  assert.ok(read<=page.length);
  assert.deepEqual(result,expected);
  assert.throws(()=>bank.restore(page.subarray(0,-1),n,shared));
}
