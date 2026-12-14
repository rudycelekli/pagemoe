"""Network-isolated single-CPU run on verified GGUF files."""
import json
from pathlib import Path
import platform
import sys

import psutil
from tokenizers import Tokenizer

from pagemoe.gguf import checkpoint
from research.metered import PROMPTS, UPSTREAM
from research.sustained import run

SOURCE = """The river survey team meets at the old mill every Sunday morning. Volunteers should wear boots and bring a notebook. Water samples collected on Sunday must reach the laboratory before the evening shift.

The first group walks upstream to check the wooden bridge and the second group stays near the mill to count birds. New volunteers can join either group. A short safety briefing takes place before the Sunday survey begins.

If heavy rain is forecast for Sunday, the coordinator will contact everyone by phone. Please avoid entering the water when the current is strong. The public footpath along the bank is open throughout the year.

At the end of each Sunday session, return your equipment to the green cabinet near the entrance. The coordinator will send a copy of the survey notes to the local school on the following day."""
TASKS = {"river": ("Return only the revised notice. Replace every Sunday with Saturday. Preserve all other "
                   "words, punctuation and paragraph breaks.\n\n"+SOURCE), "code": PROMPTS["code"]}


def order(task, repeat):
    modes = ["lookup8", "paced", "metered", "plain"]
    if task == "code":
        modes = modes[2:]+modes[:2]
    return modes[::-1] if repeat else modes


def main(tasks=TASKS, sequence=order, upstream_modes=UPSTREAM):
    root, clean, patched = map(Path, sys.argv[1:])
    if clean.samefile(patched):
        raise ValueError("expected distinct binaries")
    group = Path("/sys/fs/cgroup")
    cpu = (group/"cpu.max").read_text().split()
    memory = int((group/"memory.max").read_text())
    swap = int((group/"memory.swap.max").read_text())
    if int(cpu[0]) != int(cpu[1]) or memory != 4<<30 or swap:
        raise ValueError("unexpected limits")
    print("LIMITS", cpu, memory, swap, flush=True)
    tok = Tokenizer.from_file(str(checkpoint(root, "4B", False, None, False)))
    print("HOST", json.dumps(dict(system=platform.system(), arch=platform.machine(),
                                  ram=psutil.virtual_memory().total, cpus=psutil.cpu_count())), flush=True)
    for task, text in tasks.items():
        for repeat in range(2):
            for mode in sequence(task, repeat):
                upstream = mode in upstream_modes
                print("Starting", task, mode, repeat, flush=True)
                row = run(clean if upstream else patched, root, "4B", mode, task, 1, tok, edit_prompt=text)
                row.update(repeat=repeat, binary="upstream" if upstream else "patched")
                print("REPLY", json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)
    print("Cgroup memory peak", (group/"memory.peak").read_text())


if __name__ == "__main__":
    main()
