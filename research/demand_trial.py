"""Charge construction of a changing MXFP4 working set, including every refill."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

from pagemoe.core import relu2
from pagemoe.demand import DemandPages
from pagemoe.pages import Pages, direct
from pagemoe.prefix import prefix
from pagemoe.storage import REV, amazon
from research.expert_trial import load
from research.live_union_trial import TEXTS

BUDGET = 4 << 20
ROOT = Path(__file__).resolve().parents[1]


def compare(inputs, d, sd, rotate):
    rows = []
    start = perf_counter()
    live = DemandPages(d, sd, BUDGET)
    construct = (perf_counter()-start)*1000
    start = perf_counter()
    policy = DemandPages(d, sd, BUDGET)
    admission = (perf_counter()-start)*1000
    with tempfile.TemporaryFile(buffering=0) as f:
        start = perf_counter()
        pages = Pages(f, d, sd, tiled=True)
        tile = (perf_counter()-start)*1000
        for i, x in enumerate(inputs):
            methods = ['direct','mapped','demand','ordered','adaptive']
            off = (i+rotate)%len(methods)
            row = {}
            for m in methods[off:]+methods[:off]:
                start = perf_counter()
                if m == 'direct':
                    a = direct(x, d, sd, parallel=False)
                elif m == 'mapped':
                    b, cost = pages.apply_mapped(x)
                elif m == 'ordered':
                    raw = live.ordered(x)
                elif m == 'adaptive':
                    adapt, decision = policy.apply(x, adaptive=True)
                else:
                    c, stats = live.apply(x)
                row[m] = (perf_counter()-start)*1000
            if not np.isfinite(c).all() or not b.tobytes()==c.tobytes()==raw.tobytes()==adapt.tobytes():
                raise ValueError('Different output')
            error = np.sum((a.astype('d')-c)**2)/max(1e-30,np.sum(c.astype('d')**2))
            if not error < 1e-7 or stats['retained'] > BUDGET:
                raise ValueError('Direct or capacity check failed')
            rows.append(dict(row, **stats, decision=decision, bytes=cost['bytes'], error=error,
                             hash=sha256(c.tobytes()).hexdigest()))
    return dict(construct=construct, admission=admission, tile=tile, rows=rows)


def run():
    previous = json.loads((ROOT/'results/union-live.json').read_text())
    ids = previous['ids']
    h, routes, source = prefix(ids)
    last = np.cumsum(list(map(len, ids)))-1
    if len(ids)!=len(TEXTS) or routes[last].tolist()!=previous['routes']:
        raise ValueError('Different final routes')
    shard = amazon(3)
    results = []
    for i, expert in enumerate(np.unique(routes[last]).tolist()):
        u, su, d, sd = load(shard, expert)
        loc = np.where(np.any(routes == expert, axis=1))[0]
        hidden = relu2(direct(h[loc], u, su, skip=False, parallel=False))
        final = hidden[np.isin(loc, last)]
        changing = [hidden[j:j+1] for j in range(len(loc))]
        repeat = compare([final]*5, d, sd, i)
        stream = compare(changing, d, sd, i)
        print(expert, len(loc), repeat['rows'][0]['formed'],flush=True)
        results.append(dict(expert=expert, locations=loc.tolist(), repeat=repeat, stream=stream))
    return dict(revision=REV, commit=os.environ.get('GITHUB_SHA'), budget=BUDGET, ids=ids,
                routes=routes.tolist(), prefixBytes=source, weightBytes=shard.bytes, experts=results)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fetch', action='store_true', required=True)
    p.add_argument('--record', type=Path, required=True)
    args = p.parse_args()
    data = json.dumps(run(), allow_nan=False, separators=(',', ':')).encode()
    with args.record.open('xb') as f:
        f.write(data)
    print(sha256(data).hexdigest())
