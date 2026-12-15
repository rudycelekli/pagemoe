const fs=require("node:fs");
const vm=require("node:vm");
const assert=require("node:assert/strict");
const html=fs.readFileSync("docs/pair.html","utf8");
const data=JSON.parse(fs.readFileSync("docs/pair.json","utf8"));
const script=fs.readFileSync("docs/pair.js","utf8");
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
  e.metric.value="total_ms";
  vm.runInNewContext(script.split('fetch("./pair.json")')[0]+"mount(db)",{document,db,URLSearchParams,location:{search:""}});
  return e;
}
const e=load(data);
const metrics=[...html.split('id="metric"')[1].split("</select>")[0].matchAll(/value="([^"]+)"/g)].map(x=>x[1]);
assert.equal(metrics.length,8);
assert.equal(e.matrix.children.length,8);
for(const [i,s] of data.studies.entries()){
  e.matrix.children[i].onclick();
  assert.equal(e.prompt.textContent,data.prompts[s.host.task]);
  assert.equal(e.badge.className.includes("pass"),s.result.win);
  assert(e.job.href.endsWith("/"+s.host.job));
  for(const m of metrics){
    e.metric.value=m;e.metric.onchange();
    assert.equal(e.chart.children.length,7);
    for(const row of e.chart.children.slice(1)){
      row.onclick();
      for(const repeat of [0,1]){
        e.repeat.value=String(repeat);e.repeat.onchange();
        const p=s.rows.find(x=>x.repeat===repeat && x.mode==="pair");
        assert.equal(e.answers.children[0].children[2].textContent,p.output);
        for(const n of [1,e.seek.max]){
          e.seek.value=n;e.seek.oninput();
          assert(e.position.textContent.includes("Token "+n+" of "));
          assert(!/undefined|NaN|Infinity/.test(e.position.textContent));
        }
      }
    }
  }
}
e.matrix.children[0].onclick();
e.sample.value="1";e.sample.onchange();
assert(e.job.href.endsWith("/"+data.repeat.host.job));
assert(e.link.href.includes("rep=1"));
const local=load({...data,repeat:null,local:true,studies:data.studies.slice(0,1)});
assert(local.job.hidden&&local.link.hidden&&local.matrix.hidden);
