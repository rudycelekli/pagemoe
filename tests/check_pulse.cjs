const fs=require("node:fs");
const vm=require("node:vm");
const assert=require("node:assert/strict");
const html=fs.readFileSync("docs/pulse.html","utf8");
const data=JSON.parse(fs.readFileSync(process.argv[2]||"docs/pulse.json","utf8"));
class Element{
  constructor(){
    this.children=[];this.style={};this.value="";this.textContent="";
    this.classList={remove(){},add(){}};
  }
  setAttribute(k,v){this[k]=v}
  replaceChildren(...a){this.children=a}
  append(...a){this.children.push(...a)}
  focus(){}
}
const e=Object.fromEntries([...html.matchAll(/ id="([^"]+)"/g)].map(x=>[x[1],new Element()]));
const document={getElementById:k=>e[k],createElement:()=>new Element()};
const fetch=async path=>({ok:path==="./pulse.json",json:async()=>data});
e.price.value="5";e.metric.value="total_ms";
vm.runInNewContext(fs.readFileSync("docs/pulse.js","utf8"),{document,fetch,URLSearchParams,location:{search:""}});
setImmediate(()=>{
  const metrics=[...html.split('id="metric"')[1].split("</select>")[0].matchAll(/value="([^"]+)"/g)].map(x=>x[1]);
  assert.equal(metrics.length,7);
  for(const s of data.studies){
    e.models.children[s.candidate==="screen"?2:Number(s.host.size==="32B-Q2")].onclick();
    e.tasks.children[Number(s.host.task==="writing")].onclick();
    if(!e.runs.hidden)e.runs.children[Number(!!s.replication)].onclick();
    assert.equal(e.prompt.textContent,data.prompts[s.host.task]);
    assert.equal(e.badge.className.includes("win"),s.result.win);
    assert(e.job.href.endsWith("/"+s.host.job));
    for(const metric of metrics){
      e.metric.value=metric;e.metric.onchange();
      assert.equal(e.chart.children.length,6);
      for(const b of e.chart.children.slice(1)){
        b.onclick();
        for(const repeat of [0,1]){
          e.repeat.value=String(repeat);e.repeat.onchange();
          const output=e.responses.children[0].children[2].textContent;
          assert(s.rows.some(r=>r.repeat===repeat&&r.output===output));
          const candidate=s.rows.find(r=>r.mode===s.candidate&&r.repeat===repeat);
          assert.equal(e.movement.children.length,candidate.audit.calls);
          e.seek.value=e.seek.max;e.seek.oninput();
          assert(e.step.textContent.startsWith("Step "+candidate.audit.calls+" "));
          for(const v of [0,5,50,100]){
            if(e.intervention.hidden)continue;
            e.price.value=String(v);e.price.oninput();
            const n=candidate.audit.states.filter(x=>x.affordable_pct>=v).length;
            assert(e.changed.textContent.includes("· "+n+" of "));
            assert.equal(e.jump.hidden,!n);
            if(n){e.jump.onclick();assert(e.explain.textContent.includes("Replaying"))}
          }
          for(const x of [e.step,e.verdict,e.versus,e.explain,...b.children]){
            assert(!/undefined|NaN|Infinity/.test(x.textContent));
          }
        }
      }
    }
  }
});
