// Rebuild the public block hashes from the verified, interleaved raw expert.
import {readFileSync} from 'node:fs';
import {compile} from '../docs/expert-compact.mjs';
import {sha,verify} from '../docs/window-core.mjs';
import {probe} from '../docs/expert-source.mjs';
import {accumulate} from '../docs/expert.mjs';
import {pageBytes,splitPage} from '../docs/expert-compact.mjs';

const bytes=readFileSync(process.argv[2]);
const source=await sha(bytes);
verify(source===JSON.parse(readFileSync('docs/compact-map.json')).source);
const {pages}=compile(bytes,'compact');
const saved=Buffer.concat(pages),hash=await sha(saved);
verify(hash==='67ab3026c747720eadcafae566ff01fbc4d339910743b87da2e21bc440ee6bb8');
const blocks=[],outputs={};
let at=0;
for(let i=0;i<pages.length;i+=4){
  const b=Buffer.concat(pages.slice(i,i+4));
  blocks.push({at,size:b.length,hash:await sha(b)});
  at+=b.length;
}
for(const seed of [83,117,221,397]){
  const x=probe(seed),y=new Float64Array(8192);
  for(let i=0;i<bytes.length;i+=pageBytes)accumulate(splitPage(bytes.subarray(i,i+pageBytes)),x,y);
  outputs[seed]=await sha(y);
}
console.log(JSON.stringify({source,outputs,manifest:{size:at,hash,blocks}},null,2));
