"""Exercise the reusable native down layout on fresh final positions."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter
from urllib.request import urlopen

import numpy as np

from pagemoe.core import relu2
from pagemoe.pages import Pages, direct, dense
from pagemoe.prefix import prefix
from pagemoe.storage import REV, amazon
from research.expert_trial import load

TEXTS = [
    'Write a function to merge two sorted streams and remove duplicates.',
    'A clockmaker opened the brass case and discovered',
    'Explain why the coastline looks longer at higher resolution.',
    '¿Cómo se calcula la mediana de cinco valores?',
]
TOKENIZER = 'c93b11a3d64e1cd925d2264178fce1741f31bf44d20ee1f2259ea2bdd01f8282'
METHODS = ['staged', 'mapped', 'lookup', 'direct']


def run(tiled=False):
    from tokenizers import Tokenizer
    url = f'https://huggingface.co/Amazon-FMR/Ergo/resolve/{REV}/tokenizer.json'
    with urlopen(url, timeout=90) as f:
        raw = f.read(64 << 20)
    if sha256(raw).hexdigest() != TOKENIZER:
        raise ValueError('Unexpected tokenizer')
    tok = Tokenizer.from_str(raw.decode())
    ids = [[2]+tok.encode(t, add_special_tokens=False).ids for t in TEXTS]
    h, routes, source = prefix(ids)
    end = np.cumsum(list(map(len, ids)))-1
    test, selected = h[end], routes[end]
    shard = amazon(3)
    results = []
    for expert in np.unique(selected).tolist():
        u, su, d, sd = load(shard, expert)
        callers = np.where(np.any(selected == expert, axis=1))[0]
        with tempfile.TemporaryFile(buffering=0) as f:
            builds = {}
            for kind in (['base'] if not tiled else (['base', 'tile'] if len(results)%2 else ['tile', 'base'])):
                file = f if kind=='tile' or not tiled else tempfile.TemporaryFile(buffering=0)
                start = perf_counter()
                page = Pages(file, d, sd, tiled=kind=='tile')
                builds[kind] = (perf_counter()-start)*1e3
                if file is f:
                    layout = page
                else:
                    other = file
            if tiled:
                f.seek(0)
                other.seek(0)
                try:
                    if f.read() != other.read():
                        raise ValueError('Layout bytes changed')
                finally:
                    other.close()
            build = builds['base']
            # The page writer only sees weights. All gating is done at execution.
            x = relu2(direct(test[callers], u, su, skip=False, parallel=False))
            ref = dense(x, d, sd).astype('d')
            def compute(name):
                if name == 'direct':
                    return direct(x, d, sd, parallel=False), None
                if name == 'staged':
                    return layout.apply(x, native=True)
                return layout.apply_mapped(x, table=name == 'lookup')
            rows = []
            bits = None
            cost = None
            for i in range(5):
                for name in METHODS[i%4:]+METHODS[:i%4]:
                    start = perf_counter()
                    y, stats = compute(name)
                    ms = (perf_counter()-start)*1e3
                    digest = sha256(y.tobytes()).hexdigest()
                    err = np.sum((y-ref)**2, axis=1)/np.sum(ref**2, axis=1)
                    if not np.all(err < 1e-7):
                        raise ValueError('Independent numerical check failed')
                    if stats:
                        bits = bits or digest
                        cost = cost or stats['bytes']
                        if digest != bits or stats['bytes'] != cost:
                            raise ValueError('Output or payload mismatch')
                    rows.append(dict(method=name, ms=ms, hash=digest, worst=float(max(err))))
            print(expert, callers, cost, {m:median(r['ms'] for r in rows[4:] if r['method']==m)
                                         for m in METHODS}, flush=True)
            results.append(dict(expert=expert, callers=callers.tolist(), buildMs=build, tileMs=builds.get("tile"),
                                bytes=cost, fileBytes=layout.size, rows=rows))
    return dict(revision=REV, commit=os.environ.get('GITHUB_SHA'), ids=ids, routes=selected.tolist(),
                experts=results, prefixBytes=source, weightBytes=shard.bytes, tokenizer=TOKENIZER)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fetch', action='store_true', required=True)
    p.add_argument('--record', type=Path, required=True)
    p.add_argument('--tiled', action='store_true')
    args = p.parse_args()
    data = json.dumps(run(args.tiled), allow_nan=False, separators=(',', ':')).encode()
    with args.record.open('xb') as f:
        f.write(data)
    print(sha256(data).hexdigest())
