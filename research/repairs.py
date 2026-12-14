"""Predeclared, target-only editing experiment. All test texts are public."""
import argparse
import json
import platform
from pathlib import Path

import psutil
from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.gguf import checkpoint
from research.sustained import EDIT, MEMO, run, stage

NOTES = """The arrival desk opens at noon in the west building. Families can leave bags at the desk while they collect their badges. A staff member will take each group from the west building to the main hall.

Wheelchair users can enter the west building through the garden gate. There is a level path from the train station to the west building, and the doors stay open until six. Ask a volunteer for directions if the route is unclear.

The tour starts outside the west building after lunch. The last stop is a small gallery on the ground floor of the west building. Please keep food and drinks outside the gallery.

At the end of the day, return your badge to the west building. The shuttle will wait near the west building for fifteen minutes before leaving for the station."""
MINUTES = """We agreed to move the design review to Friday. Each team will send its draft to the project lead by Thursday evening. The Friday session will include time to discuss changes to the budget.

The first workshop on Friday will focus on customer feedback. We will collect questions before the session and share the answers after the meeting. Anyone joining by phone on Friday should use the link in the calendar invitation.

Our second meeting on Friday will cover the release schedule. The engineering team will present the test results, and the support team will explain how it plans to update the help center. We expect to finish by four on Friday afternoon.

If you are away on Friday, please send a short note to your manager. The team will publish a recording of the Friday discussion along with the final action list."""
CASES = {
    "visitor": (NOTES, "west", "east"),
    "meeting": (MINUTES, "Friday", "Monday"),
    "single": (MEMO, "Tuesday", "Thursday"),
}
ORDER = ("lookup24", "repair", "ngram", "align", "lookup48", "plain")


def prompt(task):
    doc, old, new = CASES[task]
    if task == "single":
        return EDIT
    return (f"Return only the complete revised text. Change every occurrence of {old} to {new}. "
            "Preserve all other words, punctuation and paragraph breaks. No introduction or quotation marks.\n\n"+doc)


def reference(task):
    doc, old, new = CASES[task]
    text = doc.replace(old, new)
    return text.replace("blue", "green") if task == "single" else text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("--ci-fetch", action="store_true")
    p.add_argument("--size", choices=["4B", "32B"], default="4B")
    args = p.parse_args()
    if args.ci_fetch:
        stage(args.root, args.size)
    tok = Tokenizer.from_file(str(checkpoint(args.root, args.size, True, None, False)))
    print("HOST", json.dumps(dict(system=platform.system(), arch=platform.machine(),
                                  ram=psutil.virtual_memory().total, cpus=psutil.cpu_count())), flush=True)
    for j, task in enumerate(CASES):
        order = ORDER[2*j:]+ORDER[:2*j]
        for repeat in range(2):
            for mode in (order if not repeat else order[::-1]):
                print("Starting", task, mode, repeat, flush=True)
                row = run(args.binary, args.root, args.size, mode, task, 2, tok, edit_prompt=prompt(task))
                length = len(row["ids"])-int(row["ids"][-1] in MODELS["qwen3"].eos)
                row.update(repeat=repeat, content_tokens=length,
                           task_check=row["output"].strip() == reference(task),
                           eligible=row["stop"] == "eos" and 128 <= length <= 512)
                print("REPLY", json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
