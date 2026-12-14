const fs = require("node:fs");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const html = fs.readFileSync("docs/sustained.html","utf8");
const data = JSON.parse(fs.readFileSync(process.argv[2]||"docs/sustained.json","utf8"));
const scope=JSON.parse(fs.readFileSync("docs/scope.json","utf8"));
class Element {
  constructor(){this.children=[];this.style={};this.value="";this.textContent=""}
  setAttribute(key,value){this[key]=value}
  replaceChildren(...nodes){this.children=nodes}
  append(...nodes){this.children.push(...nodes)}
  focus(){}
}
const e=Object.fromEntries(Array.from(html.matchAll(/ id="([^"]+)"/g),m=>[m[1],new Element()]));
e.metric.value="total_ms";e.width.value="32";e.document.value="visitor";
const document={getElementById:id=>e[id],createElement:()=>new Element(),createElementNS:()=>new Element()};
const fetch=async url=>({ok:true,json:async()=>url==="./scope.json"?scope:data});
vm.runInNewContext(fs.readFileSync("docs/sustained.js","utf8"),{document,fetch});
setImmediate(()=>{
  const metrics = [...html.split('id="metric"')[1].split("</select>")[0].matchAll(/value="([^"]+)"/g)].map(m=>m[1]);
  assert.equal(metrics.length,9);
  for(const study of data.studies){
    e.study.value=study.name;e.study.onchange();
    for(const [task,res] of Object.entries(study.results)){
      e.task.value=task;e.task.onchange();
      for(const [i,round] of res.rounds.entries()){
        e.repeat.value=String(i);e.repeat.onchange();
        const cases=study.rows.filter(r=>r.task===task&&r.repeat===i);
        assert.equal(e.card.hidden,!cases.length);
        assert.equal(e.verdict.textContent.includes("Incomplete"),!!round.missing.length);
        for(const metric of metrics){
          e.metric.value=metric;e.metric.onchange();
          assert.equal(e.bars.children.length,cases.length);
          for(const [j,bar] of e.bars.children.entries()){
            bar.onclick();
            assert(!bar.children[2].textContent.includes("NaN"));
            assert(!e.verdict.textContent.includes("NaN"));
            assert.equal(e.bars.children[j]["aria-pressed"],"true");
            assert.equal(e.prompt.textContent,data.prompts[task]);
            assert(cases.some(r=>r.output===e.answer.textContent));
            for(const path of e.plot.children)assert(!/NaN|undefined/.test(path.d));
          }
        }
      }
    }
  }
  for(const [task,group] of Object.entries(scope.tasks)){
    e.document.value=task;e.document.onchange();
    assert.equal(group.rows.length,1024);
    for(const width of [8,16,32,49]){
      e.width.value=String(width);e.width.onchange();
      e.exception.onclick();
      assert(e.effect.textContent.includes("extra"));
      e.all.onclick();
      assert(e.effect.textContent.includes("saved"));
      for(const b of e.switches.children)b.onclick();
      assert(e.effect.textContent.includes("tie"));
      assert(e.population.textContent.includes("256 patterns"));
    }
  }
});
