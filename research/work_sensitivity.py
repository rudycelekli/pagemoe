"""Paired source-level bootstrap. A sensitivity analysis, not a timing study."""
import argparse
import json
from pathlib import Path

import numpy as np

from research.metered_replay import MODES


def interval(data, mode, draws=5000, seed=215):
    """Resample sentences, keeping their four alternative references together."""
    count = data["sentences"]
    rows = data["rows"]
    if [(r["ref"],r["line"]) for r in rows] != [(j,i+1) for j in range(4) for i in range(count)]:
        raise ValueError("missing or reordered source group")
    scores = np.array([[3*r["length"], r[mode][0]+2*r[mode][1]] for r in rows], dtype=np.int64)
    grouped = scores.reshape(4,count,2).sum(axis=0)
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(0,draws,100):
        indices = rng.integers(count,size=(min(100,draws-i),count))
        totals = grouped[indices].sum(axis=1)
        samples.extend(100*(1-totals[:,1]/totals[:,0]))
    lower, upper = np.percentile(samples,[2.5,97.5])
    return dict(reduction_pct=100*(1-grouped[:,1].sum()/grouped[:,0].sum()),
                lower_pct=float(lower), upper_pct=float(upper))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    args = p.parse_args()
    data = json.loads(args.file.read_text())
    print(json.dumps({m:interval(data,m) for m in MODES},indent=2,allow_nan=False))


if __name__=="__main__":
    main()
