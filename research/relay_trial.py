"""Prospective two-thread CPU test. No model text is executed."""
from pathlib import Path
import random
import sys
from time import monotonic

from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.bench import timing
from pagemoe.gguf import checkpoint, flags, require_pair, serve
from research.ledger_trial import main

TASKS={
    "gaps": (
        "Write a Python function missing_pages(pages, last) for a scanning desk. Pages is an unsorted "
        "list of integer page numbers already scanned. There may be duplicates, negative values, "
        "zero and entries greater than last. The integer last is nonnegative. Return a new list "
        "of all missing page numbers in increasing order from 1 through last inclusive. Ignore "
        "entries outside this range. Do not change the caller's list. Use no imports. Aim for "
        "expected O(len(pages) + last) time. Include a docstring explaining the approach, time "
        "and space complexity and one useful comment. Add exactly three plain assert statements "
        "calling missing_pages with these inputs and comparing against literal expected lists: "
        "([], 0), ([4, 2, 2, -1, 8], 5), and ([3, 1, 2], 3). Output only one fenced Python code block."
    ),
    "museum": (
        "Write a plain-language welcome guide for first-time visitors to a local history museum. "
        "Use a short title and exactly four body paragraphs. Aim for 40 to 50 words per paragraph. "
        "The complete guide including the title must have 120 to 220 words. "
        "First describe entry through the blue doors on Market Street. Admission is free. "
        "The museum opens at 10 am and closes at 5 pm on Saturdays. "
        "Next, tell visitors that a printed map is available at the desk and the lift is opposite the desk. "
        "In paragraph three explain that photography without flash is welcome in the main galleries "
        "and that photography is forbidden in the textile room. "
        "Finally explain that the courtyard has picnic tables and food must stay outside the galleries. "
        "Direct questions to visit@example.org. Use a friendly tone. Do not invent amenities, "
        "fees, policies or hours. Output only the guide without bullets or a signature."
    )
}
CLEAN=("plain","stock1","stock2","lookup24")
MODES=(*CLEAN,"stripe","relay")


def order(size,task,repeat):
    arms=list(MODES)
    random.Random("relay-v1-"+size+task).shuffle(arms)
    return arms[::-1] if repeat else arms


def measure(bins,root,size,task,threads,mode,repeat,*,prompts,ablation=None):
    binary="upstream" if mode in CLEAN else "metered"
    args=flags(root,size,mode,threads)
    cmd=[str(bins[binary]),*args]
    capture=dict(ids=[],token_ms=[])
    pieces=[]
    start=monotonic()
    path=checkpoint(root,size,"-md" in args,None,False)
    verified=monotonic()
    tok=Tokenizer.from_file(str(path))
    ids=tok.encode(MODELS["qwen3"].chat(prompts[task]),add_special_tokens=False).ids
    ready=monotonic()
    stats=serve(cmd,mode if mode not in CLEAN else "stock",ids,512,pieces.append,
                capture=capture,public_trial=True,origin=start,relay_ablation=ablation)
    wall=monotonic()-start
    return dict(size=size,task=task,mode=mode,repeat=repeat,binary=binary,threads=threads,
                input_ids=ids,output="".join(pieces),stop=stats["stop"],load_s=stats["setup_s"],
                verify_ms=(verified-start)*1000,files_ms=(ready-start)*1000,wall_ms=wall*1000,
                offset_ms=stats["request_offset_s"]*1000,first_text_s=stats["first_text_s"],
                **capture,**timing(capture["token_ms"],stats["request_s"]*1000))


if __name__=="__main__":
    if "--constrained" in sys.argv:
        require_pair(Path("backend/metered"),ledger=True,stripe=True,relay=True)
        start=monotonic()
        checkpoint(Path("models").resolve(),sys.argv[1],True,None,False)
        print("RELAYCHECK",monotonic()-start,flush=True)
    main(tasks=TASKS,modes=MODES,sequence=order,runner=measure)
