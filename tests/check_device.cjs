const fs=require("node:fs");
const vm=require("node:vm");
const assert=require("node:assert/strict");
const html=fs.readFileSync("docs/device.html","utf8");
const data=JSON.parse(fs.readFileSync("docs/device.json","utf8"));
const script=fs.readFileSync("docs/device.js","utf8");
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
  vm.runInNewContext(script.split('fetch("./device.json")')[0]+"mount(db)",{document,db,URLSearchParams,location:{search:""}});
  return e;
}
const e=load(data);
const metrics=[...html.split('id="metric"')[1].split("</select>")[0].matchAll(/value="([^"]+)"/g)].map(x=>x[1]);
assert.equal(metrics.length,7);
assert.equal(data.studies.length,16);
assert.equal(data.repeats.length,2);
for(const s of data.studies.concat(data.repeats)){
  const size=s.host.size,task=s.host.task;
  const j=["14B","32B-Q2","4B"].indexOf(size),k=["revision","refactor","code","writing"].indexOf(task);
  const wide=k<0,idx=["letter","rename"].indexOf(task);
  if(wide)e.followup.children[4+3*j+idx].onclick();
  else e.overview.children[6+5*j+k].onclick();
  if(data.repeats.includes(s)){
    assert(!e.replica.hidden);
    e.sample.value="1";e.sample.onchange();
    assert(e.link.href.endsWith("rep=1"));
  }
  assert.equal(e.prompt.textContent,data.prompts[task]);
  for(const v of [1,100]){
    e.count.value=String(v);e.count.oninput();
    assert(!/undefined|NaN|Infinity/.test(e.scenario.textContent));
  }
  assert.equal(e.badge.className.includes("pass"),s.result.win);
  assert.equal(e.job.hidden,size==="4B");
  if(size!=="4B")assert(e.job.href.endsWith("/"+s.host.job));
  assert.equal(e.prices.children.length,wide?7:5);
  for(const metric of metrics){
    e.metric.value=metric;e.metric.onchange();
    assert.equal(e.chart.children.length-1,s.rows.length/2);
    for(const b of e.chart.children.slice(1)){
      b.onclick();
      for(const repeat of [0,1]){
        e.repeat.value=String(repeat);e.repeat.onchange();
        assert(s.rows.some(r=>r.repeat===repeat&&r.output===e.answers.children[0].children[2].textContent));
        const r=s.rows.find(r=>r.mode===(wide?"wide":"device")&&r.repeat===repeat);
        const events=r.wide||r.device||r.lookup.device;
        assert.equal(e.steps.children.length,events.length+Number(!!r.audit.gap));
        if(r.audit.gap){
          e.seek.value=String(r.audit.gap.index);e.seek.oninput();
          assert(e.why.textContent.includes("not recorded"));
        }
        e.seek.value=e.seek.max;e.seek.oninput();
        assert(e.step.textContent.startsWith("Step "+(events.length+Number(!!r.audit.gap))+" "));
        for(const x of [e.step,e.verdict,e.why,e.amortize,e.sim,...b.children])
          assert(!/undefined|NaN|Infinity/.test(x.textContent));
      }
    }
  }
  if(size!=="4B"){
    const own=load({...data,local:true,repeats:[],studies:[s]});
    assert(own.job.hidden&&own.matrix.hidden&&own.raw.hidden);
    assert.equal(own.prompt.textContent,data.prompts[task]);
  }
}
