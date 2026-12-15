"""Diagnostic only. Reuse the trail prompt after observing its identity failure."""
from pathlib import Path
import sys
from time import monotonic

from pagemoe.gguf import checkpoint,require_pair
from research.ledger_trial import main
from research.relay_components import TASKS
from research.relay_trial import measure

MODES=("plain","stripe","relay","stock1","relay-aligned")


def order(size,task,repeat):
    return MODES[::-1] if repeat else MODES


if __name__=="__main__":
    if "--constrained" in sys.argv:
        require_pair(Path("backend/metered"),ledger=True,stripe=True,relay="relay-aligned")
        start=monotonic()
        checkpoint(Path("models").resolve(),sys.argv[1],True,None,False)
        print("RELAYCHECK",monotonic()-start,flush=True)
    main(tasks=TASKS,modes=MODES,sequence=order,runner=measure)
