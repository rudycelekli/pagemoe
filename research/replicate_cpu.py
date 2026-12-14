"""Repeat one public CPU comparison offline with a local pair of trusted binaries."""
import argparse
import json
import os
from pathlib import Path
import platform
import sys

import psutil
from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.bench import timing
from pagemoe.gguf import checkpoint, flags, serve, MODELS_GGUF, GGUF
from pagemoe.gguf_fit import estimate, threads
from pagemoe.resources import memory_available
from research.pulse import TASKS, order
from research.screen import order as screen_order
from research.pulse_report import check, comparison
from research.replicate import digest


def trial(bins, root, size, task, mode, index, workers, tok, reviews):
    ids = tok.encode(MODELS["qwen3"].chat(TASKS[task]),add_special_tokens=False).ids
    pieces, capture = [], dict(ids=[],token_ms=[])
    patched = mode in ("adaptive","pulse","screen")
    binary = "metered" if patched else "upstream"
    cmd = [str(bins[binary]), *flags(root,size,mode,workers)]
    result = serve(cmd,mode if patched else "stock",ids,512,pieces.append,capture=capture)
    row = dict(size=size,task=task,repeat=index,mode=mode,binary=binary,threads=workers,
               input_ids=ids,output="".join(pieces),stop=result["stop"],load_s=result["setup_s"],
               **capture,**timing(capture["token_ms"],result["request_s"]*1000))
    try:
        check(row,tok,reviews,threads=workers)
    except ValueError:
        print("Unverified trial",mode,"stop",row["stop"],"last IDs",capture["ids"][-3:],
              "server",capture["server"],"calls",len(capture.get(mode,[])),
              "drafted",sum(r[0] for r in capture["rounds"]),
              "accepted",sum(r[2] for r in capture["rounds"]),
              "final rounds",capture["rounds"][-2:],file=sys.stderr)
        raise
    row["reviewed"] = row["digest"] in reviews
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path,help="cache with verified GGUF pair and tokenizer")
    p.add_argument("pair",type=Path,help="build.sh DIRECTORY --pair output")
    p.add_argument("--size",choices=MODELS_GGUF,required=True)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--method",choices=("pulse","screen"),default="pulse")
    p.add_argument("--threads",type=int,choices=range(1,17))
    p.add_argument("--out",type=Path,required=True,help="new local JSON Lines file")
    args = p.parse_args()
    root = args.directory.resolve()
    workers = args.threads or threads()
    bins = {key:(args.pair/key).resolve() for key in ("upstream","metered")}
    if not all(b.is_file() and os.access(b,os.X_OK) for b in bins.values()):
        p.error("build two trusted executables with build.sh DIRECTORY --pair first")
    hashes = {k:digest(v) for k,v in bins.items()}
    if len(set(hashes.values()))!=2:
        p.error("the paired executables must differ")
    available = memory_available()
    plan = estimate(root,args.size,available)
    if not plan["fits_pair"] or plan["with_draft_download_bytes"]:
        p.error("both cached models, tokenizer and memory headroom required. Check pagemoe gguf-fit")
    tok = Tokenizer.from_file(str(checkpoint(root,args.size,True,None,False)))
    path = Path(__file__).resolve().parents[1]/"docs"/"pulse.json"
    reviews = json.loads(path.read_text())["reviews"] if path.is_file() else {}
    host = dict(system=platform.system(),arch=platform.machine(),ram=psutil.virtual_memory().total,
                cpus=psutil.cpu_count(),available=available,threads=workers,method=args.method,
                model_sha256=MODELS_GGUF[args.size][-1],draft_sha256=GGUF[1][-1],**hashes)
    sequence = screen_order if args.method=="screen" else order
    rows = []
    with args.out.open("x") as f:
        def record(tag,data):
            print(json.dumps({"type":tag,"data":data},allow_nan=False,separators=(",",":")),file=f,flush=True)
        record("HOST",host)
        for i in (0,1):
            for mode in sequence(args.task,i):
                if memory_available()<plan["with_draft_budget_bytes"]:
                    p.error("available memory fell below the planning margin. Retaining partial measurements")
                row = trial(bins,root,args.size,args.task,mode,i,workers,tok,reviews)
                record("REPLY",row)
                rows.append(row)
                label = ("pass" if row["correct"] else "fail") if row["reviewed"] else "unreviewed"
                print(f"{i+1} {mode:9} {row['content_tokens']:3} tokens   {row['total_ms']/1000:6.2f} s   "
                      f"first {row['first_ms']/1000:.2f} s   max gap {row['max_gap_ms']:.0f} ms   "
                      f"answer {label}",file=sys.stderr,flush=True)
        result = comparison(rows,args.method)
        result["unreviewed"] = sorted({r["digest"] for r in rows if not r["reviewed"]})
        record("RESULT",result)
        print(json.dumps(result))


if __name__=="__main__":
    main()
