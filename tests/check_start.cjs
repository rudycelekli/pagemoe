const fs=require("node:fs");
const vm=require("node:vm");
const assert=require("node:assert/strict");
const html=fs.readFileSync("docs/start.html","utf8");
const data=JSON.parse(fs.readFileSync("docs/start.json","utf8"));
const script=fs.readFileSync("docs/start.js","utf8").split('fetch("./start.json")')[0];
class Element{
  constructor(){this.children=[];this.style={};this.value="";this.textContent="";}
  setAttribute(k,v){this[k]=v}
  replaceChildren(...a){this.children=a}
  append(...a){this.children.push(...a)}
}
function load(db,search=""){
  const e=Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(x=>[x[1],new Element()]));
  e.view.children=[...html.matchAll(/<button value="([^"]+)"/g)].map(x=>Object.assign(new Element(),{value:x[1]}));
  const document={getElementById:k=>e[k],createElement:()=>new Element(),createElementNS:()=>new Element()};
  vm.runInNewContext(script+"mount(db)",{document,db,URLSearchParams,location:{search}});
  return e;
}
const e=load(data,"?view=unknown&size=invalid&clock=constructor&pair=constructor");
assert.equal(e.pair.value,"engine");
assert.equal(e.view.children.length,3);
for(const button of e.view.children){
  button.onclick();
  assert.equal(e.matrix.children.length,4);
  for(const option of e.pair.children){
    e.pair.value=option.value;e.pair.onchange();
    assert.equal(e.scores.children.length,4);
    for(const i of [0,1,2,3]){
      e.matrix.children[i].onclick();
      const g=data.studies.find(g=>e.job.href.endsWith("/"+g.host.job));
      assert(g);
      assert(Object.values(data.prompts).includes(e.prompt.textContent));
      for(const order of ["0","1"]){
        e.order.value=order;e.order.onchange();
        for(const k of ["first_id_ms","first_text_ms","elapsed_ms"]){
          e.clock.value=k;e.clock.onchange();
          const fresh=button.value==="fresh";
          assert.equal(e.rows.children.length,fresh?4:2);
          assert.equal(e.bars.children.length,e.rows.children.length);
          assert.equal(e.answers.children.length,2);
          for(const box of e.answers.children)assert(g.rows.some(r=>r.output===box.children[2].textContent));
          for(const pos of [1,e.seek.max]){
            e.seek.value=pos;e.seek.oninput();
            assert(e.cursor.textContent.includes("Token "+pos+" "));
            assert.equal(e.trace.children.length,3);
            for(const path of e.trace.children)assert(!/undefined|NaN|Infinity/.test(path.d));
            assert.equal(e.trace.children[2].d,pos===1?"M0 0V148":"M1000 0V148");
          }
          for(const item of [e.detail,e.outcome,e.cursor,e.focus,e.sample,...e.bars.children.map(b=>b.children[2])])
            assert(!/undefined|NaN|Infinity/.test(item.textContent));
        }
      }
    }
    const restored=load(data,e.link.href);
    assert.equal(restored.link.href,e.link.href);
    assert.equal(restored.outcome.textContent,e.outcome.textContent);
  }
  e.size.value="14B";e.size.onchange();
  assert.equal(e.matrix.children.length,2);
  e.size.value="all";e.size.onchange();
}
const local=load({...data,local:true,studies:[data.studies[0]]},"?view=warm&size=32B-Q2");
assert.equal(local.matrix.children.length,1);
assert(local.view.hidden&&local.filter.hidden&&local.raw.hidden&&local.job.hidden&&local.link.hidden);
const session=load({...data,local:true,studies:[data.studies.at(-1)]},"?view=fresh");
assert(!session.view.hidden&&session.view.children[0].hidden&&session.job.hidden);
assert.equal(session.matrix.children.length,2);
assert.equal(session.pair.value,"second");
session.view.children[1].onclick();
assert.equal(session.pair.value,"stripe");
