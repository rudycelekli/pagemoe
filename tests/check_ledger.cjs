const fs=require("node:fs");
const vm=require("node:vm");
const assert=require("node:assert/strict");
const html=fs.readFileSync("docs/ledger.html","utf8");
const data=JSON.parse(fs.readFileSync("docs/ledger.json","utf8"));
const script=fs.readFileSync("docs/ledger.js","utf8");
class Element{
  constructor(){
    this.parentElement={};this.children=[];this.style={};this.value="";this.textContent="";
    this.classList={remove(){},add(){}};
  }
  setAttribute(k,v){this[k]=v}
  replaceChildren(...a){this.children=a}
  append(...a){this.children.push(...a)}
  focus(){}
  scrollIntoView(){}
}
function load(db){
  const e=Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(x=>[x[1],new Element()]));
  const document={getElementById:k=>e[k],createElement:()=>new Element()};
  e.metric.value="wall_ms";e.price.value="60";
  vm.runInNewContext(script.split('fetch("./ledger.json")')[0]+"mount(db)",{document,db,URLSearchParams,location:{search:""}});
  return e;
}
const e=load(data);
const metrics=[...html.split('id="metric"')[1].split("</select>")[0].matchAll(/value="([^"]+)"/g)].map(x=>x[1]);
assert.equal(metrics.length,9);
assert.equal(e.matrix.children.length,8);
for(const [i,s] of data.studies.entries()){
  e.matrix.children[i].onclick();
  assert.equal(e.prompt.textContent,data.prompts[s.host.task]);
  if(i===0)assert(e.difference.textContent.includes("First text difference"));
  assert.equal(e.badge.className.includes("pass"),s.results.ledger.win);
  assert(e.job.href.endsWith("/"+s.host.job));
  for(const m of metrics){
    e.metric.value=m;e.metric.onchange();
    assert.equal(e.chart.children.length,11);
    for(const r of e.chart.children.slice(2)){
      r.onclick();
      assert.equal(r['aria-pressed'],"true");
      assert(!/undefined|NaN|Infinity/.test(r.children[2].textContent));
    }
  }
  for(const repeat of [0,1]){
    e.repeat.value=String(repeat);e.repeat.onchange();
    const p=s.rows.find(x=>x.repeat===repeat&&x.mode==="ledger");
    assert.equal(e.track.children.length,p.decisions.length-1);
    assert.equal(e.answers.children[0].children[2].textContent,p.output);
    for(const n of [1,e.seek.max]){
      e.seek.value=n;e.seek.oninput();
      assert(e.event.textContent.includes("Step "+n+" /"));
      assert(!/undefined|NaN|Infinity/.test(e.event.textContent));
    }
    for(const n of [0,60,120]){
      e.price.value=n;e.price.oninput();
      assert(!/undefined|NaN|Infinity/.test(e.cost.textContent));
    }
  }
}
assert(e.baseline.textContent.includes("14 of 16"));
e.policy.value="always";e.policy.onchange();
assert(e.baseline.textContent.includes("16 of 16"));
assert(e.tally.textContent.includes("2 / 8"));
for(const [i,s] of data.studies.entries()){
  e.matrix.children[i].onclick();
  assert(e.summary.textContent.includes("Same output IDs"));
  assert.equal(e.badge.className.includes("pass"),s.results.always.win);
  assert(e.link.href.includes("policy=always"));
  assert.equal(e.chart.children[1].children[0].textContent,"Always");
  assert(e.arrival.textContent.includes("stayed ahead"));
  assert(e.event.textContent.includes("always offer"));
  e.reference.value="plain";e.reference.onchange();
  assert(e.route.textContent.includes("Plain"));
  assert(!e.arrival.textContent.includes("undefined"));
  e.reference.value="stock1";e.reference.onchange();
  assert.equal(e.answers.children[0].children[2].textContent,s.rows.find(r=>r.mode==="always"&&!r.repeat).output);
}
e.matrix.children[0].onclick();
e.sample.value="1";e.sample.onchange();
assert(e.job.href.endsWith("/"+data.replica.host.job));
assert(e.link.href.includes("repeat=1"));
assert(e.answers.children[0].children[1].textContent.includes("missing exact"));
assert(!e.badge.className.includes("pass"));
const local=load({...data,replica:null,local:true,studies:data.studies.slice(0,1)});
assert(local.job.hidden&&local.link.hidden&&local.matrix.hidden);
