// Run the production renderer against committed results, without a browser.
const fs = require("node:fs");
const assert = require("node:assert/strict");
const vm = require("node:vm");
const html = fs.readFileSync("docs/duel.html","utf8");
const data = JSON.parse(fs.readFileSync("docs/duel.json","utf8"));
class Element {
  constructor(){this.children=[];this.style={};this.value="";this.textContent=""}
  setAttribute(key,value){this[key]=value}
  replaceChildren(...nodes){this.children=nodes}
  append(...nodes){this.children.push(...nodes)}
  focus(){}
}
const byId = Object.fromEntries(Array.from(html.matchAll(/ id="([^"]+)"/g),m=>[m[1],new Element()]));
byId.metric.value="total_ms";byId.depth.value="5";byId.price.value="25";
const document={getElementById:id=>byId[id],createElement:()=>new Element()};
const fetch = async url=>{assert.equal(url,"./duel.json");return {json:async()=>data}};
vm.runInNewContext(fs.readFileSync("docs/duel.js","utf8"),{document,fetch});
setImmediate(()=>{
  const metrics = Array.from(html.matchAll(/<option value="([^"]+)"/g),m=>m[1]);
  assert.equal(metrics.length,7);
  for (const task of Object.keys(data.tasks)){
    byId[task].onclick();
    assert.equal(byId.prompt.textContent,data.tasks[task][0].prompt);
    for(let d=1;d<=7;d++){
      byId.depth.value=String(d);byId.depth.onchange();
      for(const price of ["0","25","100"]){
        byId.price.value=price;byId.price.oninput();
        assert(!byId.verdict.textContent.includes("NaN"));
        assert(byId.verdict.textContent.includes("Break-even"));
      }
    }
    for(const metric of metrics){
      byId.metric.value=metric;byId.metric.onchange();
      const rows=data.tasks[task];
      assert.equal(byId.bars.children.length,rows.length);
      for(const [i,row] of [...rows].sort((a,b)=>order(a)-order(b)).entries()){
        const bar=byId.bars.children[i];bar.onclick();
        assert.equal(byId.answer.textContent,row.output);
        assert.equal(byId.ids.textContent,"IDs · "+row.ids.join("  "));
        assert.equal(byId.dots.children.length,7);
        assert(byId.job.href.endsWith("/job/"+data.jobs[task]));
        assert(!bar.children[2].textContent.includes("NaN"));
        assert.equal(byId.bars.children[i]["aria-pressed"],"true");
        const width=bar.children[1].children.reduce((sum,p)=>sum+parseFloat(p.style.width),0);
        const max=Math.max(...rows.map(r=>r[metric]))||1;
        assert(Math.abs(width-100*row[metric]/max)<1e-6);
      }
    }
  }
  console.log("Passed all groups, all measures, output text, IDs, bar widths and job links.");
});
function order(row){return ["plain","resident","draft","fixed","joint","llama","llama-draft"].indexOf(row.mode)}
