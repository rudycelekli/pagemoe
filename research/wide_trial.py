"""Prospective follow-up on two new edits. See wide-plan.md for the decisions."""
import argparse
import json
from pathlib import Path
import platform
import time

from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.bench import timing
from pagemoe.device import calibrate
from pagemoe.gguf import checkpoint, flags, serve, MODELS_GGUF
from research.pulse import RAM
from research.replicate import digest

LETTER = """Thank you for helping with the Riverside neighborhood garden. This month we are preparing the beds for spring and making room for new gardeners.

Meet at the west gate of the Riverside garden. A volunteer will be there to check names and hand out gloves. Please bring a water bottle and a hat. We have tools for everyone, including small shovels for children.

If you have extra seeds, put them in a paper envelope and write the name of the plant on the front. Set the envelope in the wooden box by the shed.

Before you leave, please rinse your gloves and return any tools to the rack. We will share a few photos in the next Riverside newsletter and send a list of jobs that still need volunteers."""
CODE = '''def read_scores(lines):
    """Parse a sequence of name and score pairs."""
    scores = {}
    for line in lines:
        name, value = line.strip().split(",")
        scores[name] = int(value)
    return scores


def top_score(lines):
    """Return the largest score or zero for empty input."""
    scores = read_scores(lines)
    return max(scores.values(), default=0)


def winners(lines):
    """Return all names tied for the lead in sorted order."""
    scores = read_scores(lines)
    if not scores:
        return []
    best = max(scores.values())
    return sorted(name for name, value in scores.items() if value == best)'''
TASKS = {
    "letter": ("Replace every occurrence of Riverside with Lakeside in this letter. Keep every other "
               "character and paragraph break exactly the same. Return the letter only.\n\n"+LETTER),
    "rename": ("Rename the Python function read_scores to parse_scores in its definition and all "
               "calls. Preserve everything else exactly, including blank lines and indentation. "
               "Return the complete code only. Do not use markdown or backticks.\n\n"+CODE),
}
EXPECTED = {"letter": LETTER.replace("Riverside","Lakeside"),
            "rename": CODE.replace("read_scores","parse_scores")}
CLEAN = ("plain","lookup8","lookup24","lookup48","stock1","stock2")


def order(task,i):
    modes = ["lookup48","stock1","device","plain","wide","lookup24","paced","lookup8","stock2"]
    if task=="rename":
        modes = modes[4:]+modes[:4]
    return modes[::-1] if i else modes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("size",choices=RAM)
    p.add_argument("task",choices=TASKS)
    args=p.parse_args()
    size,task=args.size,args.task
    root=Path("models").resolve()
    bins={k:Path("backend",k).resolve() for k in ("upstream","metered")}
    group=Path("/sys/fs/cgroup")
    cpu=list(map(int,(group/"cpu.max").read_text().split()))
    memory=int((group/"memory.max").read_text())
    swap=int((group/"memory.swap.max").read_text())
    if cpu[0]!=cpu[1]*4 or memory!=RAM[size]<<30 or swap:
        p.error("wrong CPU or memory allocation")
    def record(tag,data):
        print(tag,json.dumps(data,separators=(",",":"),allow_nan=False),flush=True)
    record("HOST",dict(size=size,task=task,system=platform.system(),arch=platform.machine(),
            threads=4,cpu=cpu,memory=memory,swap=swap,model_sha256=MODELS_GGUF[size][-1],
            builds={k:digest(v) for k,v in bins.items()}))
    tok=Tokenizer.from_file(str(checkpoint(root,size,True,None,False)))
    ids=tok.encode(MODELS["qwen3"].chat(TASKS[task]),add_special_tokens=False).ids
    start=time.monotonic()
    profile,measure=calibrate(bins["metered"],root,size,4,tok,wide=True)
    costs=profile["prices_us"]
    record("CALIBRATION",dict(prices_us=costs,total_s=time.monotonic()-start,**measure))
    for i in range(2):
        for m in order(task,i):
            print("Starting",m,i,flush=True)
            key="upstream" if m in CLEAN else "metered"
            capture=dict(ids=[],token_ms=[])
            pieces=[]
            cmd=[str(bins[key]),*flags(root,size,m,4)]
            res=serve(cmd,"stock" if m in CLEAN else m,ids,512,pieces.append,
                      capture=capture,prices=costs[:5] if m=="device" else costs)
            record("REPLY",dict(size=size,task=task,repeat=i,mode=m,binary=key,threads=4,
                   input_ids=ids,output="".join(pieces),stop=res["stop"],load_s=res["setup_s"],
                   **capture,**timing(capture["token_ms"],res["request_s"]*1000)))
    print("PEAK",(group/"memory.peak").read_text(),flush=True)


if __name__=="__main__":
    main()
