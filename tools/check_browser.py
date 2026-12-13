"""End-to-end test of the same browser worker used on the website. Downloads ~131 MB."""

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

reference = json.loads((Path(__file__).resolve().parents[1] / "results/story.json").read_text())
with sync_playwright() as p:
    browser = p.chromium.launch(
        channel="chrome", args=["--disk-cache-size=1", "--disable-background-networking"]
    )
    t = browser.new_page()
    t.on("console", lambda m: print(m.text[:120], flush=True) if m.type == "error" else None)
    t.goto(sys.argv[1])
    results = t.evaluate(
        """async refs=>{
        const worker=new Worker('./model.js'),rows=[];
        for (const ref of refs){
            const result=await new Promise((resolve,reject)=>{
                let input,output,first;
                worker.onerror=e=>reject(Error(e.message));
                worker.onmessage=({data:d})=>{
                    if(d.type==='error')reject(Error(d.message));
                    if(d.type==='ready')input=d.input;
                    if(d.type==='step'){output=d.output;if(d.output.length===1)first=d.trace;}
                    if(d.type==='done')resolve({input,output,first});
                };
                worker.postMessage({prompt:ref.prompt,verify:true,count:ref.output.length});
            });
            rows.push(result);
        }
        worker.terminate();
        return rows;
    }""",
        reference,
    )
    for record, expected in zip(results, reference):
        for field in ("input", "output", "first"):
            if record[field] != expected[field]:
                raise AssertionError((field, record[field], expected[field]))
    print("Browser matches PyTorch on", sum(len(r["output"]) for r in results), "generated tokens.")
    browser.close()
