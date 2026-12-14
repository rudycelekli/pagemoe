"""Frozen CPU workload. Only public prompts. No evaluation of model code."""
import json
import platform
import sys
from pathlib import Path

import psutil
from tokenizers import Tokenizer

from pagemoe.gguf import MODELS_GGUF, checkpoint
from research.sustained import run

TASKS = {
    "code": ("Write a Python function merge_ranges(ranges) to merge overlapping or touching closed "
             "integer intervals. The input is a list of valid (start, end) tuples in arbitrary order. "
             "Return a sorted list of tuples. Do not mutate the input. Handle an empty list. "
             "Use O(n log n) time. Include a short docstring with two concrete doctest examples, "
             "one with unsorted overlapping intervals and one with touching intervals. "
             "Use helpful inline comments. Output just one fenced Python code block."),
    "writing": ("Write a customer email for a small photo printing business about a service outage. "
                "Online orders were unavailable from 09:10 to 10:05 UTC on Monday. Existing orders "
                "were unaffected. Checkout is working again. Ask customers who did not receive a "
                "confirmation to check their order history before trying again. If they see a duplicate "
                "charge, ask them to email help@example.com. Do not invent a cause, compensation or "
                "a recovery timeline. Use a subject line and a calm, conversational tone. "
                "Aim for 110 to 150 words. Output the email only."),
}
RAM = {"14B": 10, "32B-Q2": 14}
MODES = ("stock2", "pulse", "stock5", "plain", "adaptive")


def order(task, repeat):
    modes = MODES if task=="code" else MODES[3:]+MODES[:3]
    return modes[::-1] if repeat else modes


def main(sequence=order):
    size, task = sys.argv[1:]
    root = Path("models")
    group = Path("/sys/fs/cgroup")
    cpu = list(map(int,(group/"cpu.max").read_text().split()))
    memory = int((group/"memory.max").read_text())
    swap = int((group/"memory.swap.max").read_text())
    if cpu[0]!=cpu[1]*4 or memory!=RAM[size]<<30 or swap:
        raise ValueError("unexpected limits")
    print("HOST",json.dumps(dict(size=size,task=task,arch=platform.machine(),cpu=cpu,memory=memory,swap=swap,
            host_ram=psutil.virtual_memory().total,model_sha256=MODELS_GGUF[size][-1])),flush=True)
    tok = Tokenizer.from_file(str(checkpoint(root,size,True,None,False)))
    for repeat in range(2):
        for mode in sequence(task,repeat):
            binary = "metered" if mode in ("adaptive","pulse","screen") else "upstream"
            print("Starting",mode,repeat,flush=True)
            row = run(Path("backend")/binary,root,size,mode,task,4,tok,edit_prompt=TASKS[task])
            row.update(binary=binary,repeat=repeat)
            print("REPLY",json.dumps(row,separators=(",",":"),allow_nan=False),flush=True)
    print("PEAK", (group/"memory.peak").read_text(),flush=True)


if __name__=="__main__":
    main()
