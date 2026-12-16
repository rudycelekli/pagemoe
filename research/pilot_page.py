"""Build the small public evidence view without dependencies on benchmark downloads."""

import json
import sys
from research.pro_report import generate as reasoning
from research.science_report import generate as science
from research.online_report import ROOT, require


def page():
    r = reasoning()
    t = science()
    d = json.loads((ROOT / "results/harbor-science.json").read_text())
    t["validation"] = d["validation"]
    t["proposals"] = d["top3"]
    t["null"] = json.loads((ROOT / "results/science-control.json").read_text())["nullMax"]
    return dict(science=t, subjects=r["subjects"], correct=r["correct"], early=r["early"])


if __name__ == "__main__":
    path = ROOT / "docs/pilots.json"
    data = json.dumps(page(), separators=(",", ":"), allow_nan=False) + "\n"
    if sys.argv[1:] == ["--write"]:
        path.write_text(data)
    else:
        require(path.read_text() == data)
