"""Private two-thread replication of the resident study. No downloads or uploads."""
import argparse
import json
from pathlib import Path
import platform
from time import monotonic

import psutil

from pagemoe.gguf import MODELS_GGUF, checkpoint, require_pair
from pagemoe.gguf_fit import estimate
from research.ledger_laptop import preflight, sample
from research.pulse import RAM
from research.replicate import digest
from research.session_trial import run, sequence


def collect(root,pair,size,out):
    bins={name:(pair/name).resolve() for name in ("upstream","metered")}
    builds={name:digest(path) for name,path in bins.items()}
    if len(set(builds.values()))!=2:
        raise ValueError("need two distinct static builds")
    processor=platform.processor() or platform.machine()
    if platform.system()=="Linux":
        processor=next((s.split(":",1)[1].strip() for s in Path("/proc/cpuinfo").read_text().splitlines()
                        if s.startswith("model name")),processor)
    with out.open("x",encoding="utf-8") as log:
        def record(tag,data):
            print(json.dumps([tag,data],separators=(",",":"),allow_nan=False),file=log,flush=True)
        start=monotonic()
        checkpoint(root,size,True,None,False)
        precheck=1000*(monotonic()-start)
        record("HOST",dict(size=size,arch=platform.machine(),system=platform.system(),processor=processor,
                           threads=2,ram_bytes=psutil.virtual_memory().total,logical=psutil.cpu_count(),
                           physical=psutil.cpu_count(logical=False),python=platform.python_version(),
                           builds=builds,model_sha256=MODELS_GGUF[size][-1],precheck_ms=precheck))
        n=0
        for mode,repeat in sequence(size):
            before=sample()
            if not estimate(root,size,before["available_bytes"])["fits_pair"]:
                raise ValueError("insufficient headroom for the next session")
            print("Starting",mode,repeat,flush=True)
            rows=run(bins,root,size,mode,repeat)
            after=sample()
            for row in rows:
                record("REPLY",dict(row,before=before,after=after))
                n+=1
        if builds!={name:digest(path) for name,path in bins.items()}:
            raise ValueError("executables changed during the comparison")
        record("COMPLETE",n)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("size",choices=RAM)
    p.add_argument("--directory",type=Path,default=Path(".cache/gguf"))
    p.add_argument("--pair",type=Path,default=Path(".cache-llama-pair"))
    p.add_argument("--out",type=Path,help="new .jsonl file, omit to check hardware and files only")
    a=p.parse_args()
    root,pair=a.directory.resolve(),a.pair.resolve()
    check=preflight(root,pair,a.size)
    if not check["checks"]:
        try:
            require_pair(pair/"metered",ledger=True,stripe=True)
        except (OSError,ValueError) as exc:
            check["checks"].append(str(exc))
    print(json.dumps(check,indent=2),flush=True)
    if not a.out:
        return
    if check["checks"]:
        p.error("resolve the checks before running")
    if a.out.suffix!=".jsonl" or a.out.with_suffix(".html").exists():
        p.error("choose a new .jsonl filename with room for a matching .html")
    collect(root,pair,a.size,a.out)
    from research.start_report import local_report
    print("Saved",local_report(a.out,root/"tokenizer.json"))


if __name__=="__main__":
    main()
