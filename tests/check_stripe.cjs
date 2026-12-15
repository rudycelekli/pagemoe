const fs=require("node:fs");
const vm=require("node:vm");
const assert=require("node:assert/strict");
const html=fs.readFileSync("docs/stripe.html","utf8");
const data=JSON.parse(fs.readFileSync("docs/stripe.json","utf8"));
const script=fs.readFileSync("docs/stripe.js","utf8");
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
function load(db,search=""){
  const e=Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(x=>[x[1],new Element()]));
  const document={getElementById:k=>e[k],createElement:()=>new Element()};
  vm.runInNewContext(script.split('// Load public measurements')[0]+"mount(db)",{document,db,URLSearchParams,location:{search}});
  return e;
}
const e=load(data);
assert.equal(e.matrix.children.length,8);
for(const [i,s] of data.studies.entries()){
  e.matrix.children[i].onclick();
  assert.equal(e.prompt.textContent,data.prompts[s.host.task]);
  assert(e.job.href.endsWith("/"+s.host.job));
  for(const [key,result] of Object.entries(s.results)){
    e.arm.value=key;e.arm.onchange();
    assert.equal(e.outcome.className==="pass",result.win);
    for(const [idx,o] of result.orders.entries()){
      e.order.value=String(idx);e.order.onchange();
      const get=m=>s.rows.find(x=>x.repeat===idx&&x.mode===m);
      const a=get(key==="plain"?"stripe-plain":"stripe");
      for(const k of ["first_id_ms","first_visible_ms","wall_ms","first_ms"]){
        e.measure.value=k;e.measure.onchange();
        assert.equal(e.vs.value,o.fastest[k]);
        assert.equal(e.rows.children.length,5);
        assert.equal(e.timing.children.length,5);
        assert.equal(e.timing.children[0].children[2].textContent,(a[k]/1000).toFixed(2)+" s");
        assert.equal(e.answers.children[0].children[2].textContent,a.output);
        assert(!/undefined|NaN|Infinity/.test(e.detail.textContent));
        for(const m of ["plain","stock1","stock2"]){
          e.vs.value=m;e.vs.onchange();
          assert.equal(e.answers.children[1].children[2].textContent,get(m).output);
          for(const n of [1,e.seek.max]){
            e.seek.value=n;e.seek.oninput();
            assert(e.cursor.textContent.includes("Token "+n+" "));
            assert(!/undefined|NaN|Infinity/.test(e.cursor.textContent));
          }
        }
      }
    }
  }
}
for(const size of ["14B","32B-Q2"]){
  e.size.value=size;e.size.onchange();
  assert.equal(e.matrix.children.length,4);
  const restored=load(data,e.link.href);
  assert.equal(restored.job.href,e.job.href);
  assert.equal(restored.link.href,e.link.href);
}
const one=load({...data,studies:data.studies.slice(0,1),local:true},"?arm=invalid&size=32B-Q2");
assert.equal(one.arm.value,"draft");
for(const id of ["job","matrix","filter","link","raw"])assert(one[id].hidden);
const panel=JSON.parse(fs.readFileSync("docs/panel.json","utf8"));
const f=load(panel,"?arm=best&vs=stock2&study=panel");
assert.equal(f.matrix.children.length,4);
assert.equal(f.arm.value,"draft");
assert(f.choice.hidden&&f.vs.disabled&&f.raw.href==="panel.json");
for(const [i,s] of panel.studies.entries()){
  f.matrix.children[i].onclick();
  assert.equal(f.outcome.className==="pass",s.results.draft.win);
  for(const [idx,o] of s.results.draft.orders.entries()){
    f.order.value=String(idx);f.order.onchange();
    assert.equal(f.vs.value,"stock1");
    assert.equal(f.timing.children.length,2);
    assert(f.detail.textContent.includes("AVX2 panels"));
    assert(f.link.href.includes("study=panel"));
    assert.equal(f.answers.children[1].children[2].textContent,s.rows.find(r=>r.mode==="stock1"&&r.repeat===idx).output);
  }
}
