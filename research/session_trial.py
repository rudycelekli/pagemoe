"""Compare independent prompts in one live server. No conversation or KV reuse."""
import argparse
import json
from pathlib import Path
import platform
from time import monotonic

from pagemoe.bench import timing
from pagemoe.gguf import MODELS_GGUF, checkpoint, require_pair
from pagemoe.resident import resident
from research.pulse import RAM
from research.replicate import digest
from research.start_trial import TASKS


def sequence(size):
    modes=["stock1","stripe"]
    if size=="32B-Q2":
        modes.reverse()
    return [(m,i) for i,order in enumerate((modes,modes[::-1])) for m in order]


def run(bins,root,size,mode,repeat):
    binary="upstream" if mode=="stock1" else "metered"
    rows=[]
    start=monotonic()
    with resident(bins[binary],root,size,mode,2,512,pipeline=True) as ask:
        for task in list(TASKS)[::-1 if repeat else 1]:
            capture=dict(ids=[],token_ms=[])
            pieces=[]
            info=ask(TASKS[task],pieces.append,capture=capture)
            rows.append(dict(size=size,task=task,mode=mode,repeat=repeat,binary=binary,threads=2,
                             output="".join(pieces),stop=info["stop"],session=info,**capture,
                             **timing(capture["token_ms"],info["request_s"]*1000)))
    total=(monotonic()-start)*1000
    for row in rows:
        row["session_wall_ms"]=total
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("size",choices=RAM)
    a=p.parse_args()
    root=Path("models").resolve()
    bins={k:(Path("backend")/k).resolve() for k in ("upstream","metered")}
    require_pair(bins["metered"],ledger=True,stripe=True)
    builds={k:digest(v) for k,v in bins.items()}
    group=Path("/sys/fs/cgroup")
    cpu=list(map(int,(group/"cpu.max").read_text().split()))
    memory=int((group/"memory.max").read_text())
    swap=int((group/"memory.swap.max").read_text())
    if cpu[0]!=2*cpu[1] or memory!=RAM[a.size]<<30 or swap or len(set(builds.values()))!=2:
        p.error("invalid limits or builds")
    start=monotonic()
    checkpoint(root,a.size,True,None,False)
    host=dict(size=a.size,arch=platform.machine(),system=platform.system(),threads=2,
              cpu=cpu,memory=memory,swap=swap,builds=builds,model_sha256=MODELS_GGUF[a.size][-1],
              precheck_ms=1000*(monotonic()-start))
    print("HOST",json.dumps(host,separators=(",",":")),flush=True)
    for mode,repeat in sequence(a.size):
        print("Starting",mode,repeat,flush=True)
        for row in run(bins,root,a.size,mode,repeat):
            print("REPLY",json.dumps(row,separators=(",",":"),allow_nan=False),flush=True)
    print("PEAK",(group/"memory.peak").read_text(),flush=True)


if __name__=="__main__":
    main()
