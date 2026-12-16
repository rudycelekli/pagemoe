"""Local Playwright fidelity probe. Run from repo root with cached MLX files."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform

from playwright.sync_api import sync_playwright

from pagemoe.adapters import MODELS
from pagemoe.qwen import Decoder
from research.codec_prompts import FREE, PROMPTS


def run(cache, out, free=False, alternative=None):
    prompts = [p for p, _ in FREE] if free else PROMPTS
    limit = 24 if free else 10
    arms = [(8, 0), (4, 0), (4, 1)] if free else [
        (8, 0), (2, 1), (2, 0), (3, 0), (3, 1), (4, 1), (4, 0)]
    if alternative:
        arms = [(8, 0), (4, 1)]
    reference = Decoder(cache, MODELS["smol"])
    expected = [dict(ids=reference.ids(p), tokens=list(reference.generate(p, limit))) for p in prompts]
    reference.close()
    del reference
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome", headless=True)
        kernel = alternative or Path("docs/codec.wasm")
        report = dict(platform=platform.machine(), browser=browser.version, prompts=prompts,
                      wasm=sha256(kernel.read_bytes()).hexdigest(),
                      engine=sha256(Path("docs/codec-model.mjs").read_bytes()).hexdigest(),
                      trials=[])
        forced = None
        for bits, mode in arms:
            page = browser.new_page()
            page.route("http://localhost:41401/", lambda r: r.fulfill(
                content_type="text/html", body='<input type="file" multiple>'))
            for name in ("codec-model.mjs", "codec.wasm"):
                page.route("http://localhost:41401/"+name, lambda r, req, name=name: r.fulfill(
                    path=kernel if name.endswith("wasm") else "docs/"+name,
                    content_type="text/javascript" if name.endswith("mjs") else "application/wasm"))
            page.goto("http://localhost:41401/")
            page.set_input_files("input", [cache/"model.safetensors", cache/"tokenizer.json"])
            t = page.evaluate("""async ([bits,mode,prompts,forced,limit])=>{
              const {create,hash}=await import('./codec-model.mjs');
              const [src,tok]=document.querySelector('input').files;
              const wasm=await (await fetch('./codec.wasm')).arrayBuffer();
              const sourceBuffer=await src.arrayBuffer(), tokenizer=await tok.arrayBuffer();
              const start=performance.now();
              const model=await create(wasm,tokenizer,bits,mode,{sourceBuffer});
              const setupMs=performance.now()-start, sha256=await hash(model.data);
              const rows=prompts.map((prompt,i)=>{
                const ref=forced?.[i];
                return model.generate(prompt,ref?.length??limit,ref);
              });
              return {bits,mode,setupMs,bytes:model.data.length,sha256,rows};
            }""", [bits, mode, prompts, None if free else forced, limit])
            page.close()
            for row, ref in zip(t["rows"], expected):
                if row["ids"] != ref["ids"]:
                    raise ValueError("tokenizer mismatch")
                if not forced and row["tokens"] != ref["tokens"]+[2]*(len(ref["tokens"]) < limit):
                    raise ValueError("8-bit greedy mismatch")
            if forced is None:
                forced = [row["tokens"] for row in t["rows"]]
            elif not free:
                for row in t["rows"]:
                    del row["text"]  # forced predictions are not free responses
            report["trials"].append(t)
            out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
            print(bits, mode, t["sha256"], sum(a == b for r, seq in zip(t["rows"], forced)
                  for a, b in zip(r["tokens"], seq)), flush=True)
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--free", action="store_true")
    parser.add_argument("--alternative", type=Path, help="Local control kernel")
    args = parser.parse_args()
    run(args.cache, args.out, args.free, args.alternative)
