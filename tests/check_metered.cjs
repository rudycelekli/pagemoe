const fs=require("node:fs");
const vm=require("node:vm");
const assert=require("node:assert/strict");
const html=fs.readFileSync("docs/metered.html","utf8");
const files={};
for(const name of ["metered","metered-replay","metered-dev"]){
  const path=name==="metered"&&process.argv[2]?process.argv[2]:"docs/"+name+".json";
  files["./"+name+".json"]=JSON.parse(fs.readFileSync(path,"utf8"));
}
class Element{
  constructor(){this.children=[];this.style={};this.value="";this.textContent=""}
  setAttribute(k,v){this[k]=v}
  replaceChildren(...a){this.children=a}
  append(...a){this.children.push(...a)}
  focus(){}
}
const e=Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(x=>[x[1],new Element()]));
const document={getElementById:k=>e[k],createElement:()=>new Element(),createElementNS:()=>new Element()};
const fetch=async path=>({ok:path in files,json:async()=>files[path]});
e.price.value="5";e.policy.value="paced";e.split.value="dev";e.metric.value="total_ms";
vm.runInNewContext(fs.readFileSync("docs/metered.js","utf8"),{document,fetch});
setImmediate(()=>{
  const studies=files["./metered.json"].studies;
  assert.equal(e.hardware.children.length,studies.length);
  const metrics=[...html.split('id="metric"')[1].split("</select>")[0].matchAll(/value="([^"]+)"/g)].map(x=>x[1]);
  assert.equal(metrics.length,6);
  for(const [i,s] of studies.entries()){
    e.hardware.children[i].onclick();
    for(const task of Object.keys(s.results)){
      e.task.value=task;e.task.onchange();
      const cases=s.rows.filter(r=>r.task===task);
      assert.equal(e.bars.children.length*2,cases.length);
      assert.equal(e.status.className==="good",s.results[task].win);
      for(const key of metrics){
        e.metric.value=key;e.metric.onchange();
        for(const [j,b] of e.bars.children.entries()){
          b.onclick();
          assert.equal(e.bars.children[j]["aria-pressed"],"true");
          for(const repeat of [0,1]){
            e.repeat.value=String(repeat);e.repeat.onchange();
            assert.equal(e.input.textContent,files["./metered.json"].prompts[task]);
            const selected=cases.find(r=>r.output===e.output.textContent&&r.repeat===repeat);
            assert(selected);
            e.seek.value="0";e.seek.oninput();
            assert(e.streams.children.every(n=>n.children[2].textContent===""));
            e.seek.value="1000";e.seek.oninput();
            assert.equal(e.streams.children[0].children[2].textContent,selected.output);
            assert(e.streams.children[1].children[2].textContent);
            assert(!/undefined|NaN/.test(e.timeline.children[0].d+e["answer-note"].textContent+e.why.textContent));
          }
        }
      }
    }
  }
  for(const key of ["dev","test"]){
    e.split.value=key;e.split.onchange();
    const data=files[key==="dev"?"./metered-dev.json":"./metered-replay.json"];
    for(const policy in data.summaries){
      if(policy==="greedy")continue;
      e.policy.value=policy;e.policy.onchange();
      for(const price of [0,5,40]){
        e.price.value=String(price);e.price.oninput();
        const tally=e.counts.children.slice(0,3).map(n=>Number(n.children[1].textContent));
        assert.equal(tally.reduce((a,b)=>a+b),data.rows.length);
        if(price===5){
          const expected=data.summaries[policy];
          assert.deepEqual(tally,[expected.wins,expected.ties,expected.losses]);
        }
        assert.equal(e.curve.children.length,120);
      }
    }
  }
});
