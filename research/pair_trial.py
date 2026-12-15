"""Two-column CPU verification pilot. Public tasks only. No model code runs."""
import argparse
import json
from pathlib import Path
import platform

from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.bench import timing
from pagemoe.gguf import checkpoint, flags, serve, MODELS_GGUF
from research.pulse import RAM
from research.replicate import digest


TASKS = {
    "unique": ("Implement unique_tags(tags) in Python for a blog editor. Given a list of strings, "
               "strip surrounding whitespace, drop empty tags and remove duplicates using str.casefold(). "
               "Keep the trimmed spelling of the first occurrence, in input order. Return a new list "
               "without modifying the input. Use expected linear time in the total input size. Include "
               "a concise docstring, explanatory comments and three assert statements for whitespace, "
               "Unicode case folding and an empty list. Return only a fenced Python code block."),
    "streak": ("Write longest_run(values) in Python for a sensor dashboard. Return the length of the "
               "longest consecutive run of equal items in a list of integers. Return zero for empty input. "
               "Use one pass and constant auxiliary space. Do not modify the input. Include a docstring "
               "explaining the algorithm and complexity, short comments and three assert statements "
               "covering the empty list, negative values and a longest run ending at the last element. "
               "Return only one fenced Python code block."),
    "clinic": ("Draft a warm email to registered participants in a free bicycle repair clinic. "
               "Saturday's clinic is moving from the park to the community hall because of rain. "
               "The hours stay the same, 10 am to noon. Bring your bike and a lock. Tools are provided. "
               "People do not have to register again. Ask those who cannot attend to email bikes@example.org "
               "so a person on the waiting list can take the place. Include a subject line, explain the change "
               "up front, and use short paragraphs. Aim for about 140 words. Do not invent details. Output the email only."),
    "receipt": ("Write a concise help-center article explaining how to find a receipt for a digital subscription. "
                "Include a descriptive title, numbered instructions, and a troubleshooting paragraph. "
                "Sign in with the purchase email, open Settings, choose Billing, select the invoice date "
                "and click Download PDF. Receipts may take up to 24 hours to appear. If one is still missing, "
                "contact billing@example.org with the order number. Never send full card details. "
                "Keep a friendly tone and aim for about 140 words. Do not invent other features. Return just the article."),
}
MODES = ("plain","stock1","stock2","lookup8","lookup24","pair")


def order(task,i):
    # Keep the kernel control and intervention adjacent. Alternate which leads.
    modes=["lookup24","stock2","stock1","pair","plain","lookup8"]
    if task in ("streak","receipt"):
        modes=["plain","lookup8","pair","stock1","lookup24","stock2"]
    return modes[::-1] if i else modes


def measure(bins,root,size,task,mode,repeat,threads,tok):
    prompt=tok.encode(MODELS["qwen3"].chat(TASKS[task]),add_special_tokens=False).ids
    binary="metered" if mode=="pair" else "upstream"
    cmd=[str(bins[binary].resolve()),*flags(root.resolve(),size,mode,threads)]
    capture=dict(ids=[],token_ms=[])
    pieces=[]
    stats=serve(cmd,"pair" if mode=="pair" else "stock",prompt,512,pieces.append,capture=capture)
    return dict(size=size,task=task,mode=mode,repeat=repeat,binary=binary,threads=threads,
                input_ids=prompt,output="".join(pieces),stop=stats["stop"],load_s=stats["setup_s"],
                **capture,**timing(capture["token_ms"],stats["request_s"]*1000))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("size",choices=MODELS_GGUF)
    p.add_argument("task",choices=TASKS)
    p.add_argument("--directory",type=Path,default=Path("models"))
    p.add_argument("--pair",type=Path,default=Path("backend"))
    p.add_argument("--threads",type=int,choices=range(1,17),default=4)
    p.add_argument("--constrained",action="store_true")
    args=p.parse_args()
    size,task,root=args.size,args.task,args.directory
    if platform.machine().lower() not in ("x86_64","amd64"):
        p.error("this experiment requires AVX2 and FMA on x86-64")
    host=dict(size=size,task=task,arch=platform.machine(),system=platform.system(),
              threads=args.threads,model_sha256=MODELS_GGUF[size][-1])
    group=Path("/sys/fs/cgroup")
    if args.constrained:
        cpu=list(map(int,(group/"cpu.max").read_text().split()))
        memory=int((group/"memory.max").read_text())
        swap=int((group/"memory.swap.max").read_text())
        if (size not in RAM or cpu[0]!=cpu[1]*4 or memory!=RAM[size]<<30 or swap or args.threads!=4):
            p.error("wrong CPU or memory allocation")
        host.update(cpu=cpu,memory=memory,swap=swap)
    else:
        from pagemoe.gguf_fit import estimate
        from pagemoe.resources import memory_available
        if not estimate(root,size,memory_available())["fits_pair"]:
            p.error("insufficient headroom for the target and draft")
    bins={k:args.pair/k for k in ("upstream","metered")}
    builds={k:digest(v) for k,v in bins.items()}
    if len(set(builds.values()))!=2:
        p.error("expected a trusted paired build")
    def record(tag,data):
        print(tag,json.dumps(data,separators=(",",":"),allow_nan=False),flush=True)
    record("HOST",dict(host,builds=builds))
    tok=Tokenizer.from_file(str(checkpoint(root,size,True,None,False)))
    for i in (0,1):
        for m in order(task,i):
            if not args.constrained and not estimate(root,size,memory_available())["fits_pair"]:
                p.error("available memory fell during the comparison")
            print("Starting",m,i,flush=True)
            record("REPLY",measure(bins,root,size,task,m,i,args.threads,tok))
    if args.constrained:
        print("PEAK",(group/"memory.peak").read_text(),flush=True)


if __name__=="__main__":
    main()
