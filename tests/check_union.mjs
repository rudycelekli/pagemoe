import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {forecast,lookahead} from '../docs/early-route.mjs';
import {openBank} from '../docs/chain.mjs';
import {fixture} from '../docs/chain-fixture.mjs';
import {runAdaptive} from '../docs/adaptive-run.mjs';
import {sha} from '../docs/window-core.mjs';

const row=id=>{const x=new Float32Array(32);x[id]=4;return x;};
assert.equal(forecast([row(3),row(7),row(7)],new Float32Array(32)),7);
assert.equal(forecast([row(3),row(2)],new Float32Array(32)),2);
assert.equal(forecast([row(3)],row(8)),8);
assert.throws(()=>forecast([new Float32Array(256)],row(4)));
const a=lookahead(pages=>({pending:Promise.resolve(pages)}));
const pages=[0];
assert.equal(a.start(0,null),false);
assert.equal(a.start(0,pages),true);
assert.equal(a.start(1,[2]),false);
assert.equal(a.take(3,pages),null);
assert.throws(()=>a.take(0,[1]));
assert.equal(await a.take(0,pages).pending,pages);
const bad=lookahead(()=>({pending:Promise.reject(Error('digest'))}));
bad.start(1,pages);
await assert.rejects(bad.drain(),/digest/);

async function sample(depth,seal,magic='PMUNION1'){
  const bytes=new Uint8Array([42]);
  const palettes=Object.fromEntries(Array.from({length:depth-1},(_,i)=>[i+1,Array.from(row(0).keys()).slice(0,15)]));
  const meta=new TextEncoder().encode(JSON.stringify({ids:[2,3,4,5],depth,seal,palettes,
    files:{emb:[[0,1,await sha(bytes),0]]},revision:'6c3135eb42c8ef2ae46eb693e1a503f57432ff26'}));
  return new Blob([bytes,meta,Buffer.from(await sha(meta),'hex'),new Uint32Array([meta.length]),magic]);
}
const seal=Array(16).fill([Array(4).fill('0'.repeat(64)),[]]);
assert.equal((await openBank(await sample(16,seal))).depth,16);
await assert.rejects(openBank(await sample(17,seal)),/depth/);
await assert.rejects(openBank(await sample(16,seal.slice(1))),/reference/);
await assert.rejects(openBank(await sample(16,seal,'PMCHAIN1')),/reference/);
await assert.rejects(openBank(await sample(16,null)),/reference/);

const mod=await WebAssembly.compile(readFileSync(new URL('../docs/adaptive.wasm',import.meta.url)));
const bank=await fixture(3,4);
const fixed=await runAdaptive(mod,bank,'joined');
bank.seal=fixed.checkpoints.map(s=>[s.hashes,s.routes]);
const early=await runAdaptive(mod,bank,'forecast');
assert.equal(early.stats.bytes,fixed.stats.bytes);
assert.equal(early.stats.predictions.length,2);
bank.seal[0][0][0]='0'.repeat(64);
await assert.rejects(runAdaptive(mod,bank,'pipeline'),/differs from reference/);
console.log('Early routing, bounded lookahead, replay and fail-closed checkpoints passed');
