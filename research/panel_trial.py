"""Two modes, restricted AVX2 build. See panel-plan.md."""
import json
from pathlib import Path
import sys
from time import monotonic

from pagemoe.gguf import checkpoint
from research.ledger_trial import main
from research.stripe_trial import TASKS, order

MODES = ("stock1","stripe")


def sequence(size,task,repeat):
    return [m for m in order(size,task,repeat) if m in MODES]


def check_build(path):
    commands = [r["command"].split() for r in json.loads(path.read_text())
                if Path(r["file"]).name in ("tiled.cpp","tiled-kernel.cpp","quants.c")]
    if not commands or not all(any(x.endswith("/"+name) for c in commands for x in c)
                               for name in ("tiled.cpp","tiled-kernel.cpp")):
        raise ValueError("no tiled build")
    for cmd in commands:
        if not any(x.endswith(("/tiled.cpp","/tiled-kernel.cpp","/x86/quants.c")) for x in cmd):
            continue
        if not {"-mavx2","-mfma","-mf16c"}<=set(cmd) or any(
                x.startswith(("-march=","-mavx512","-mavxvnni")) for x in cmd):
            raise ValueError("unexpected ISA flags")
    print("PANELBUILD avx2 fma f16c")


if __name__=="__main__":
    if sys.argv[1:2]==["--check-build"]:
        check_build(Path(sys.argv[2]))
    else:
        if "--constrained" in sys.argv:
            t=monotonic()
            checkpoint(Path("models").resolve(),sys.argv[1],True,None,False)
            print("PRECONDITION",monotonic()-t,flush=True)
        main(tasks=TASKS,modes=MODES,sequence=sequence)
