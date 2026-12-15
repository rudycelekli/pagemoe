"""Public fresh-process trial with a cache eviction request before each run."""
import os
from pathlib import Path
import sys
from time import monotonic

from tokenizers import Tokenizer
from pagemoe.adapters import MODELS
from pagemoe.bench import timing
from pagemoe.gguf import GGUF, MODELS_GGUF, checkpoint, flags, gguf_name, serve
from research.ledger_trial import main
from research.pulse import RAM

TASKS = {
    "runs": (
        "Write a Python function group_runs(values) for a sensor logger. Given a list of integers, "
        "return a new list of (value, count) tuples for consecutive runs, preserving order. "
        "Separated occurrences must stay separate. Use one pass without imports and leave the input "
        "unchanged. Include a docstring describing time and space complexity, one useful comment, "
        "and exactly these three assert examples with literal expected outputs: [], [-4], and "
        "[3, 3, 1, 3, 3, 3]. Return only one fenced Python code block."
    ),
    "repair": (
        "Draft a helpful public notice for a neighborhood bicycle repair day. Write a short title "
        "and exactly three paragraphs of about 50 words each. Use 120 to 180 words in total. "
        "In the first paragraph give the date, time and location: Saturday June 7, 10 am to 2 pm, "
        "inside the library courtyard. The event is free and no registration is needed. "
        "In the second paragraph explain that volunteers can patch flat tires and adjust brakes. "
        "Ask riders to bring their bicycle and any spare parts. In the last paragraph explain that "
        "repairs are first come, first served and may involve a wait. Questions go to bikes@example.org. "
        "Keep it friendly and practical. Do not invent services, policies or logistics. Output only the notice."
    )
}
ARMS = {"serial":("stock1",False), "draft":("stock1",True),
        "plain":("plain",True), "stripe":("stripe",True)}


def order(size,task,repeat):
    # Balance the four starting positions across the size/task matrix.
    i = list(RAM).index(size)*2+list(TASKS).index(task)
    names = list(ARMS)
    seq = names[i:]+names[:i]
    return seq[::-1] if repeat else seq


def disk_reads():
    for line in Path("/proc/self/io").read_text().splitlines():
        if line.startswith("read_bytes:"):
            return int(line.split()[1])
    raise ValueError("missing Linux storage counters")


def request_eviction(root,size):
    for name in ("tokenizer.json",gguf_name(MODELS_GGUF[size]),gguf_name(GGUF[1])):
        with (root/name).open("rb") as f:
            os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)


def measure(bins,root,size,task,threads,arm,repeat,*,prompts):
    mode,pipeline = ARMS[arm]
    binary = "metered" if mode=="stripe" else "upstream"
    cmd = [str(bins[binary]),*flags(root,size,mode,threads)]
    capture = dict(ids=[],token_ms=[])
    pieces = []
    constrained = "--constrained" in sys.argv
    if constrained:
        request_eviction(root,size)
    before = disk_reads() if constrained else None
    started = monotonic()
    path = checkpoint(root,size,mode!="plain",None,False,pipeline=pipeline)
    checked = monotonic()
    read = disk_reads()-before if constrained else None
    tok = Tokenizer.from_file(str(path))
    prompt = tok.encode(MODELS["qwen3"].chat(prompts[task]),add_special_tokens=False).ids
    ready = monotonic()
    stats = serve(cmd,"stripe" if mode=="stripe" else "stock",prompt,512,pieces.append,
                  capture=capture,public_trial=True,origin=started)
    end = monotonic()
    return dict(size=size,task=task,mode=mode,arm=arm,pipeline=pipeline,repeat=repeat,
                binary=binary,threads=threads,input_ids=prompt,output="".join(pieces),
                stop=stats["stop"],load_s=stats["setup_s"],read_bytes=read,eviction=constrained,
                verify_ms=(checked-started)*1000,files_ms=(ready-started)*1000,
                offset_ms=stats["request_offset_s"]*1000,wall_ms=(end-started)*1000,
                first_text_s=stats["first_text_s"],**capture,
                **timing(capture["token_ms"],stats["request_s"]*1000))


if __name__=="__main__":
    main(tasks=TASKS,modes=tuple(ARMS),sequence=order,runner=measure)
