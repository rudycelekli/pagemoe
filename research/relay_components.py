"""Separate causal controls on an additional, previously untested writing task."""
from pathlib import Path
import random
import sys
from time import monotonic

from pagemoe.gguf import checkpoint, require_pair
from research.ledger_trial import main
from research.relay_trial import measure

TASKS={
    "trail": (
        "Turn the following editor's notes into a self-contained guide for people using a riverside "
        "path for the first time. Write for residents of a small town. Use a short title, then four "
        "compact paragraphs in the order described below. Write between 125 and 205 words total. "
        "Keep directions specific and welcoming. Use only the supplied information.\n"
        "Opening paragraph: Pine Landing is the starting point. The whole loop is three kilometres "
        "and it usually takes around 50 minutes on foot. The route is marked with green circles. "
        "Second paragraph: from Pine Landing, follow the lower path east along the river. "
        "At the wooden bridge stay on the near bank and turn left towards the orchard. "
        "Do not cross the bridge. Third paragraph: the orchard has a bench. From there follow the "
        "upper path back to Pine Landing. After heavy rain the lower path can be muddy. "
        "If the lower path is closed, follow posted signs and do not go around barriers. "
        "Last paragraph: take drinking water and carry all rubbish home. Report a damaged sign to "
        "paths@example.org with a short description and the nearest marker number. Do not mention "
        "entry fees, opening times, facilities other than the bench, or accessibility. "
        "Avoid headings after the title, lists, footnotes and sign-offs. Return only the finished guide."
    )
}
MODES=("stripe","bulk","fixed","persist","relay")


def order(size,task,repeat):
    arms=list(MODES)
    random.Random("relay-components-v1-"+size+task).shuffle(arms)
    return arms[::-1] if repeat else arms


def run(bins,root,size,task,threads,mode,repeat,*,prompts):
    ablation=None if mode in ("stripe","relay") else mode
    row=measure(bins,root,size,task,threads,"relay" if ablation else mode,repeat,
                prompts=prompts,ablation=ablation)
    row["mode"]=mode
    return row


if __name__=="__main__":
    if "--constrained" in sys.argv:
        require_pair(Path("backend/metered"),ledger=True,stripe=True,relay=True)
        start=monotonic()
        checkpoint(Path("models").resolve(),sys.argv[1],True,None,False)
        print("RELAYCHECK",monotonic()-start,flush=True)
    main(tasks=TASKS,modes=MODES,sequence=order,runner=run)
