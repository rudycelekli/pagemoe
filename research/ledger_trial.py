"""Public, prospective CPU comparison. No model-generated program is run."""
import argparse
import json
import platform
import random
from pathlib import Path
import time

from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.bench import timing
from pagemoe.gguf import LEDGER, STRIPE, MODELS_GGUF, checkpoint, flags, require_pair, serve
from pagemoe.gguf_fit import estimate
from pagemoe.resources import memory_available
from research.pulse import RAM
from research.replicate import digest

TASKS = {
    "batches": ("Implement batches(items, size) in Python for a shipping tool. Return a list of consecutive "
                "slices of the input list, each containing size elements except possibly the last. "
                "Return [] for no items. For any integer size less than 1 raise ValueError even when items is empty. "
                "Do not mutate items. Use no imports. Include a docstring explaining time and space complexity, "
                "a short comment about the final slice, and three assert examples covering empty input, "
                "an exact multiple and a shorter final batch. Return only one fenced Python block."),
    "balances": ("Implement balances(entries) in Python for a volunteer treasurer. The input is a list of "
                 "(name, amount) pairs, with exact string names and signed integer amounts in cents. "
                 "Return a new dict summing amounts by name. Include zero and negative final balances. "
                 "Do not mutate entries. Use one pass and no imports. Include a docstring explaining time "
                 "and space complexity, a helpful inline comment and three assert examples covering empty input, "
                 "repeated names with cancellation and a negative balance. Return only one fenced Python block."),
    "move": ("Write an email of 130 to 160 words to members of a community pottery studio. Include a subject "
             "line and four short paragraphs. Explain the temporary change first. From May 4 through May 9, "
             "members must collect finished work at the front desk instead of the kiln room because the flooring "
             "is being replaced. Collection hours are 2 pm to 6 pm each day. Bring a membership card and a box. "
             "If a friend collects on your behalf, email clay@example.org in advance with the friend's full name. "
             "Classes continue as scheduled. Use a warm, clear tone. Do not invent any facts. Output only the email."),
    "backup": ("Write a 130 to 160 word help article for a notes app. Use a descriptive title, a brief introduction, "
               "numbered steps, and a troubleshooting paragraph. Explain how to export a notebook before closing an "
               "account. Open the notebook, choose File, select Export, choose Markdown, and save the ZIP file. "
               "Before closing the account, open the ZIP and confirm the notes are present. Attachments are excluded "
               "and must be saved separately. If the export fails, retry once. If it fails again contact "
               "notes@example.org with the error message but never send private notes. Do not invent features. "
               "Write in a friendly, practical voice. Output only the article."),
}
CLEAN = ("plain","stock1","stock2","lookup8","lookup24")
MODES = (*CLEAN,"off","pair","always","censored","ledger")


def order(size, task, repeat):
    seq = list(MODES)
    random.Random(f"ledger-01-{size}-{task}").shuffle(seq)
    return seq[::-1] if repeat else seq


def measure(bins, root, size, task, threads, mode, repeat, *, prompts=TASKS):
    binary = "upstream" if mode in CLEAN else "metered"
    policy = mode if mode in (*LEDGER,*STRIPE,"pair") else "stock"
    args = flags(root,size,"stock1" if mode=="off" else mode,threads)
    cmd = [str(bins[binary]),*args]
    capture = dict(ids=[],token_ms=[])
    pieces = []
    started = time.monotonic()
    tok = Tokenizer.from_file(str(checkpoint(root,size,"-md" in args,None,False)))
    prompt = tok.encode(MODELS["qwen3"].chat(prompts[task]),add_special_tokens=False).ids
    ready = time.monotonic()
    stats = serve(cmd,policy,prompt,512,pieces.append,capture=capture,public_trial=True)
    end = time.monotonic()
    return dict(size=size,task=task,mode=mode,repeat=repeat,binary=binary,threads=threads,
                input_ids=prompt,output="".join(pieces),stop=stats["stop"],load_s=stats["setup_s"],
                files_ms=(ready-started)*1000,wall_ms=(end-started)*1000,
                first_text_s=stats["first_text_s"],**capture,
                **timing(capture["token_ms"],stats["request_s"]*1000))


def main(*, tasks=TASKS, modes=MODES, sequence=order, runner=measure):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size",choices=RAM)
    p.add_argument("task",choices=tasks)
    p.add_argument("--directory",type=Path,default=Path("models"))
    p.add_argument("--pair",type=Path,default=Path("backend"))
    p.add_argument("--threads",type=int,choices=range(1,9),default=2)
    p.add_argument("--constrained",action="store_true")
    p.add_argument("--out",type=Path,help="new local JSONL evidence file")
    a = p.parse_args()
    size,task,root = a.size,a.task,a.directory.resolve()
    bins = {k:(a.pair/k).resolve() for k in ("upstream","metered")}
    require_pair(bins["metered"],ledger=True,stripe="stripe" in modes)
    builds = {k:digest(v) for k,v in bins.items()}
    if len(set(builds.values()))!=2:
        p.error("need a fresh static paired build")
    import psutil
    host = dict(size=size,task=task,arch=platform.machine(),system=platform.system(),threads=a.threads,
                model_sha256=MODELS_GGUF[size][-1],builds=builds,ram_bytes=psutil.virtual_memory().total,
                logical=psutil.cpu_count(),physical=psutil.cpu_count(logical=False),python=platform.python_version())
    group = Path("/sys/fs/cgroup")
    if a.constrained:
        cpu = list(map(int,(group/"cpu.max").read_text().split()))
        memory = int((group/"memory.max").read_text())
        swap = int((group/"memory.swap.max").read_text())
        if cpu[0]!=2*cpu[1] or memory!=RAM[size]<<30 or swap or a.threads!=2:
            p.error("wrong limits")
        host.update(cpu=cpu,memory=memory,swap=swap)
    else:
        from research.ledger_laptop import sample
        if not a.out:
            p.error("choose a new --out file for your local evidence")
        host["processor"] = platform.processor() or platform.machine()
        if platform.system()=="Linux":
            host["processor"] = next((l.split(":",1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                                      if l.startswith("model name")),host["processor"])
    out = a.out.open("x",encoding="utf-8") if a.out else None

    def record(tag,data):
        if out:
            print(json.dumps([tag,data],separators=(",",":"),allow_nan=False),file=out,flush=True)
        else:
            print(tag,json.dumps(data,separators=(",",":"),allow_nan=False),flush=True)

    try:
        record("HOST",host)
        for repeat in (0,1):
            for mode in sequence(size,task,repeat):
                if not a.constrained and not estimate(root,size,memory_available())["fits_pair"]:
                    p.error("not enough headroom for a complete run")
                print("Starting",mode,repeat,flush=True)
                if not a.constrained:
                    before = sample()
                row = runner(bins,root,size,task,a.threads,mode,repeat,prompts=tasks)
                if not a.constrained:
                    row.update(before=before,after=sample())
                record("REPLY",row)
        if a.constrained:
            print("PEAK",(group/"memory.peak").read_text(),flush=True)
        else:
            record("COMPLETE",len(modes)*2)
    finally:
        if out:
            out.close()


if __name__=="__main__":
    main()
