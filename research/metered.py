"""Forward/reverse comparison on public inputs. Raw model text is never executed."""
import argparse
import json
from pathlib import Path
import platform

import psutil
from tokenizers import Tokenizer

from pagemoe.gguf import checkpoint
from research import repairs, sustained

NOTICE = """The morning train from London will depart from platform four at nine. Anyone travelling to London before breakfast should check the departure board in the main hall. Tickets for the London service can also be purchased from the conductor.

There is a small cafe near the end of the platform. Passengers returning from London can collect their luggage from the office behind the cafe. The last train to London will wait for the evening connection from the airport.

For assistance, speak to a member of the station team before boarding. If your journey starts in London, the information desk is beside the ticket machines. Passengers who need help changing trains in London can reserve a seat near the front of the carriage.

Please keep your ticket until you leave the station. We hope you enjoy your time in London and look forward to welcoming you back."""
PROMPTS = {
    "train": ("Return only the following notice with every occurrence of London changed to Paris. "
              "Keep all other words, punctuation and paragraph breaks unchanged.\n\n"+NOTICE),
    "guide": sustained.TASKS["guide"],
    "visit": repairs.prompt("visit"),
    "code": sustained.TASKS["code"],
}
EXPECTED = {"train": NOTICE.replace("London", "Paris"), "visit": repairs.reference("visit")}
UPSTREAM = {"plain", "lookup8", "ngram", "stock2"}


def order(task, repeat):
    modes = ["plain", "metered", "lookup8", "guarded", "ngram" if task in EXPECTED else "stock2"]
    k = list(PROMPTS).index(task)
    modes = modes[k:]+modes[:k]
    return modes[::-1] if repeat else modes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "clean", "patched"):
        p.add_argument(name, type=Path)
    p.add_argument("--ci-fetch", action="store_true")
    args = p.parse_args()
    if args.clean.samefile(args.patched):
        p.error("independent executables required")
    if args.ci_fetch:
        sustained.stage(args.root, "4B")
    tok = Tokenizer.from_file(str(checkpoint(args.root, "4B", True, None, False)))
    print("HOST", json.dumps(dict(system=platform.system(), arch=platform.machine(),
                                  ram=psutil.virtual_memory().total, cpus=psutil.cpu_count())), flush=True)
    for task, text in PROMPTS.items():
        for repeat in range(2):
            for mode in order(task, repeat):
                clean = mode in UPSTREAM
                print("Starting", task, mode, repeat, flush=True)
                row = sustained.run(args.clean if clean else args.patched, args.root, "4B",
                                    mode, task, 2, tok, edit_prompt=text)
                row.update(repeat=repeat, binary="upstream" if clean else "patched")
                print("REPLY", json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
