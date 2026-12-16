const fs=require("node:fs");
const vm=require("node:vm");
const assert=require("node:assert/strict");
const html=fs.readFileSync("docs/relay.html","utf8");
const data=JSON.parse(fs.readFileSync("docs/relay.json","utf8"));
const script=fs.readFileSync("docs/relay.js","utf8").split('fetch("./relay.json")')[0];
class Element{
  constructor(){this.children=[];this.style={};this.value="";this.textContent="";}
  setAttribute(k,v){this[k]=v}
  replaceChildren(...a){this.children=a}
  append(...a){this.children.push(...a)}
}
function load(db,search=""){
  const e=Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(x=>[x[1],new Element()]));
  e.view.children=[...html.matchAll(/<button value="([^"]+)"/g)].map(x=>Object.assign(new Element(),{value:x[1]}));
  const document={getElementById:k=>e[k],createElement:()=>new Element()};
  vm.runInNewContext(script+"mount(db)",{document,db,URLSearchParams,location:{search}});
  return e;
}
const e=load(data,"?view=unknown&size=invalid&clock=constructor&pair=constructor");
assert.equal(e.pair.value,"best");
assert.equal(e.view.children.length,2);
for(const button of e.view.children){
  button.onclick();
  const primary=button.value==="panel";
  const n=primary?4:2;
  assert.equal(e.matrix.children.length,n);
  for(const option of e.pair.children){
    e.pair.value=option.value;e.pair.onchange();
    assert.equal(e.scores.children.length,4);
    assert.equal(e.checks.children.length,primary?6:4);
    const wins=data.studies.filter(g=>g.results[option.value]?.win&&(g.host.task==="trail")!==primary);
    assert.equal(e.checks.children.at(-1).children[1].textContent,wins.length+" / "+n);
    for(let i=0;i<n;i++){
      e.matrix.children[i].onclick();
      const g=data.studies.find(g=>e.job.href.endsWith("/"+g.host.job));
      assert.equal(e.prompt.textContent,data.prompts[g.host.task]);
      for(const order of ["0","1"]){
        e.order.value=order;e.order.onchange();
        for(const k of e.clock.children.map(x=>x.value)){
          e.clock.value=k;e.clock.onchange();
          assert.equal(e.rows.children.length,primary?6:5);
          assert.equal(e.all.children.length,e.rows.children.length);
          assert.equal(e.answers.children.length,2);
          const rows=g.rows.filter(r=>r.repeat===+order);
          const relay=rows.find(r=>r.mode==="relay");
          const other=rows.find(r=>r.mode===g.results[option.value].pairs[+order].best[k]);
          assert(e.outcome.textContent.includes((relay[k]/1000).toFixed(2)));
          assert(e.outcome.textContent.includes((other[k]/1000).toFixed(2)));
          assert.equal(e.answers.children[0].children[2].textContent,relay.output);
          assert.equal(e.answers.children[1].children[2].textContent,other.output);
          assert.equal(e.log.children.length,relay.relay.length);
          assert.equal(e.steps.children.length,15);
          for(const pos of [2,16]){
            e.seek.value=pos;e.seek.oninput();
            assert(e.gap.textContent.includes("token "+pos+" "));
          }
          for(const item of [e.detail,e.outcome,e.gap,e.focus,e.sample,e.match,e.traceText])
            assert(!/undefined|NaN|Infinity/.test(item.textContent));
        }
      }
    }
    const restored=load(data,e.link.href);
    assert.equal(restored.link.href,e.link.href);
    assert.equal(restored.outcome.textContent,e.outcome.textContent);
  }
  e.size.value="14B";e.size.onchange();
  assert.equal(e.matrix.children.length,n/2);
  e.size.value="all";e.size.onchange();
}
const local=load({...data,local:true,studies:[data.studies[0]]},"?view=components&size=32B-Q2");
assert.equal(local.matrix.children.length,1);
assert(local.view.hidden&&local.filter.hidden&&local.raw.hidden&&local.job.hidden&&local.link.hidden);
