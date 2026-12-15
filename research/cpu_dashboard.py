"""Check a local CPU replication and turn it into an offline HTML report."""
import argparse
import base64
import json
from pathlib import Path

from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.gguf import GGUF, MODELS_GGUF, verify
from research.pulse import TASKS, order
from research.screen import order as screen_order
from research.pulse_report import check, comparison

DOCS = Path(__file__).resolve().parents[1]/"docs"


def reconstruct(records,tok,reviews):
    if [r["type"] for r in records]!=["HOST"]+["REPLY"]*10+["RESULT"]:
        raise ValueError("need one complete comparison")
    host = records[0]["data"]
    rows = [r["data"] for r in records[1:-1]]
    method = host["method"]
    task,size = rows[0]["task"],rows[0]["size"]
    if (method not in ("pulse","screen") or task not in TASKS or size not in MODELS_GGUF
            or host["model_sha256"]!=MODELS_GGUF[size][-1] or host["draft_sha256"]!=GGUF[1][-1]
            or host["upstream"]==host["metered"] or host["threads"] not in range(1,17)):
        raise ValueError("invalid local configuration")
    sequence = order if method=="pulse" else screen_order
    if [(r["size"],r["task"],r["repeat"],r["mode"]) for r in rows]!=[
            (size,task,i,m) for i in (0,1) for m in sequence(task,i)]:
        raise ValueError("invalid reply order")
    notes = {}
    for r in rows:
        check(r,tok,reviews,threads=host["threads"])
        notes[r["digest"]] = reviews.get(r["digest"],dict(note="No matching published review. Inspect the answer."))
    result = comparison(rows,method)
    # Recompute using this checkout's exact answer reviews. A saved verdict is never trusted.
    study = dict(candidate=method,host=dict(host,size=size,task=task),result=result,rows=rows)
    return dict(local=True,studies=[study],prompts=TASKS,reviews=notes)


def standalone(data,name="pulse"):
    page = (DOCS/(name+".html")).read_text()
    icon = base64.b64encode((DOCS/"mark.svg").read_bytes()).decode()
    page = page.replace('="mark.svg"','="data:image/svg+xml;base64,'+icon+'"')
    base = "https://rudycelekli.github.io/pagemoe/"
    for url in ("./","metered.html","pulse.html",name+".json"):
        page = page.replace(f'href="{url}"',f'href="{base}{url}"')
    script = (DOCS/(name+".js")).read_text()
    marker = "// Load public measurements" if name=="stripe" else f'fetch("./{name}.json")'
    script = script[:script.index(marker)]
    # Treat all generated text as untrusted, including embedded closing tags.
    payload = json.dumps(data,separators=(",",":"),allow_nan=False).replace("<","\\u003c")
    return page.replace(f'<script src="{name}.js"></script>','<script>'+script+'mount('+payload+');</script>')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records",type=Path,help="local JSON Lines output from research.replicate_cpu")
    p.add_argument("--tokenizer",type=Path,default=Path(".cache/gguf/tokenizer.json"))
    p.add_argument("--out",type=Path,required=True,help="new HTML file")
    args = p.parse_args()
    verify(args.tokenizer,*MODELS["qwen3"].tokenizer)
    tok = Tokenizer.from_file(str(args.tokenizer))
    reviews = json.loads((DOCS/"pulse.json").read_text())["reviews"]
    data = reconstruct([json.loads(line) for line in args.records.read_text().splitlines()],tok,reviews)
    page = standalone(data)
    with args.out.open("x",encoding="utf-8") as f:
        f.write(page)
    print(f"Wrote {args.out}. This report contains machine details, timings and generated text.")


if __name__=="__main__":
    main()
