"""Offline Qwen3 4B comparison. Uses only built-in public edits and trusted local executables."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys

import psutil
from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.bench import timing
from pagemoe.gguf import checkpoint, flags, serve, MODELS_GGUF
from research import bursts
from research.metered_report import EXACT, PROMPTS, check_row, outcome


def measure(binary, root, mode, task, repeat, threads, tok):
    ids = tok.encode(MODELS["qwen3"].chat(PROMPTS[task]), add_special_tokens=False).ids
    pieces, capture = [], dict(ids=[],token_ms=[])
    clean = mode in bursts.UPSTREAM
    cmd = [str(binary), *flags(root,"4B",mode,threads)]
    result = serve(cmd, "stock" if clean else mode, ids, 512, pieces.append, capture=capture)
    row = dict(task=task, repeat=repeat, mode=mode, binary="upstream" if clean else "patched",
               size="4B", threads=threads, input_ids=ids, output="".join(pieces),
               stop=result["stop"], load_s=result["setup_s"], **capture,
               **timing(capture["token_ms"],result["request_s"]*1000))
    check_row("local",row,tok,{},threads=threads)
    return row


def digest(binary):
    h = hashlib.sha256()
    with binary.open("rb") as f:
        for part in iter(lambda:f.read(1<<20),b""):
            h.update(part)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path,help="verified 4B GGUF and tokenizer")
    p.add_argument("pair",type=Path,help="trusted build.sh DIRECTORY --pair output")
    p.add_argument("--task",choices=sorted(EXACT),default="river")
    p.add_argument("--threads",type=int,choices=range(1,17),default=1)
    p.add_argument("--out",type=Path,required=True,help="new local JSON Lines file")
    args = p.parse_args()
    root = args.directory.resolve()
    bins = {k:(args.pair/k).resolve() for k in ("upstream","metered")}
    if not all(b.is_file() and os.access(b,os.X_OK) for b in bins.values()):
        p.error("build two trusted executables with build.sh DIRECTORY --pair first")
    hashes = {k+"_sha256":digest(v) for k,v in bins.items()}
    if len(set(hashes.values()))!=2:
        p.error("expected different executables")
    tok = Tokenizer.from_file(str(checkpoint(root,"4B",False,None,False)))
    host = dict(system=platform.system(),arch=platform.machine(),ram=psutil.virtual_memory().total,
                cpus=psutil.cpu_count(),model_sha256=MODELS_GGUF["4B"][-1],**hashes)
    rows = []
    with args.out.open("x") as f:
        def write(tag,data):
            print(json.dumps({"type":tag,"data":data},separators=(",",":"),allow_nan=False),file=f,flush=True)
        write("HOST",host)
        for repeat in (0,1):
            for mode in bursts.order(args.task,repeat):
                binary = bins["upstream" if mode in bursts.UPSTREAM else "metered"]
                row = measure(binary,root,mode,args.task,repeat,args.threads,tok)
                rows.append(row)
                write("REPLY",row)
                print(f"{repeat+1} {mode:9} {row['content_tokens']:3} tokens   "
                      f"{row['total_ms']/1000:6.2f} s   first {row['first_ms']/1000:.2f} s   "
                      f"max gap {row['max_gap_ms']:.0f} ms   answer {row['correct']}",file=sys.stderr,flush=True)
        summary = {m:outcome("local",rows,args.task,m) for m in ("paced","paced4")}
        write("RESULT",summary)
        print(json.dumps({m:v["win"] for m,v in summary.items()}))


if __name__=="__main__":
    main()
