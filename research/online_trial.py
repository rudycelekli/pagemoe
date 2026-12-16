"""Pinned public input panel for prompt-independent rolling execution."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import sys
from threading import Lock
from urllib.request import urlopen

import numpy as np

from pagemoe.online import Online
from pagemoe.storage import REV, fetch
from pagemoe.stream import Budget
from research.live_union_trial import TOKENIZER

PANEL = {
    'deep': ('Glass sings.', 32),
    'code': ('def mirror(xs): return xs[::-1]', 5),
    'french': ('Le vent soulève trois feuilles.', 5),
}


def encode(text):
    from tokenizers import Tokenizer
    url = f'https://huggingface.co/Amazon-FMR/Ergo/resolve/{REV}/tokenizer.json'
    with urlopen(url,timeout=90) as f:
        raw = f.read(64<<20)
    if sha256(raw).hexdigest()!=TOKENIZER:
        raise ValueError('tokenizer digest')
    return [2]+Tokenizer.from_str(raw.decode()).encode(text,add_special_tokens=False).ids


def source(gib):
    budget = Budget(gib << 30,0)
    lock = Lock()
    def reserve(n):
        with lock:
            budget.reserve(n)
    def read(url, start, n):
        return fetch(url,start,n,reserve)
    return budget,read


def run(case):
    text,depth = PANEL[case]
    ids = encode(text)
    if len(ids)>20:
        raise ValueError('unexpected token count')
    budget,reader = source(96 if depth==32 else 36)
    engine = Online(reader=reader)
    print('Study',case,ids,flush=True)
    def status(s):
        print(s['layer'],s['experts'],s['builds'],s['hashes']['live'][-1],
              round(s['elapsed'],1),budget.charged,flush=True)
    _,result = engine.forward(ids,depth,verify=True,progress=status)
    result.update(case=case, ids=ids, revision=REV, tokenizer=TOKENIZER, charged=budget.charged,
                  requests=budget.requests, commit=os.environ.get('GITHUB_SHA'),
                  numpy=np.__version__, python=sys.version.split()[0], machine=platform.machine())
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fetch',action='store_true',required=True)
    p.add_argument('--case',choices=PANEL,required=True)
    p.add_argument('--record',type=Path,required=True)
    a=p.parse_args()
    data=json.dumps(run(a.case),allow_nan=False,separators=(',',':')).encode()
    with a.record.open('xb') as f:
        f.write(data)
    print(sha256(data).hexdigest())
