"""Rebuild the three-block comparison from the complete paired observations."""
from collections import Counter
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean

from pagemoe.storage import REV
from research.chain_trial import ARMS, FOLLOW, STUDIES, check, order_for

CASES = ['repeat', 'seed', 'python', 'train']
ROOT = Path(__file__).resolve().parents[1]


def require(condition):
    if not condition:
        raise ValueError('Invalid three-block observation')


def number(v):
    return type(v) in (int, float) and isfinite(v) and v > 0


def digest(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value)


def summarize(data, study):
    ids = STUDIES[study][:5]
    require(data['study'] == study and data['revision'] == REV and data['ids'] == ids)
    require(re.fullmatch('[0-9a-f]{40}', data['commit']))
    setup = data['setup']
    require(all(number(setup[k]) for k in ('bundleBytes', 'indexBytes', 'setupSeconds', 'sourceBytes',
                                           'individualScaleBytes', 'sharedScaleBytes')))
    require(len(data['nmse']) == 3 and all(len(v) == len(ids) and all(
        type(e) in (float, int) and 0 <= e < 1e-7 for e in v) for v in data['nmse']))
    trials = data['trials']
    require(set(trials) == {'node', 'chrome'})
    ref = trials['node'][0]
    require(digest(ref['index']))
    routes = [s['routes'] for s in ref['checkpoints'][1:]]
    require(len(routes) == 2 and all(len(layer) == len(ids) for layer in routes))
    for layer in routes:
        for row in layer:
            require(len(row) == len(set(row)) == 8 and all(type(i) is int and 0 <= i < 256 for i in row))
    scans = sum((n+3)//4 for layer in routes for n in Counter(sum(layer, [])).values())
    hashes = check(ref, routes)
    require(all(digest(v) for row in hashes for v in row))
    order = order_for(study)
    arms = ARMS if study in CASES[:2] else FOLLOW
    summary = dict(setup=setup['setupSeconds'], size=setup['bundleBytes'], routes=routes, hashes=hashes, ids=ids,
                   peakNMSE=max(map(max, data['nmse'])), methods=arms)
    stats = {}
    for host, runs in trials.items():
        require([r['method'] for r in runs] == order+order[::-1])
        for row in runs:
            method = row['method']
            check(row, routes, hashes)
            if host == 'node':
                require(row['ids'] == ids and row['index'] == ref['index'] and not row['synthetic'])
            s = row['stats']
            require(all(type(s[k]) is int and s[k] > 0 for k in (
                'wasm', 'bytes', 'reads', 'scans', 'denseBytes', 'expertBytes')))
            require(s == stats.setdefault(method, s))
            require(s['scans'] == (16*len(ids) if method.endswith('Serial') else scans))
            require(s['bytes'] > s['expertBytes'] + s['denseBytes'])
            if not method.startswith('packed') and method != 'simd':
                require(s['denseBytes'] == 4816*524288)
            if method.startswith('raw'):
                require(s['expertBytes'] == s['scans']*35651584)
            prev = 0
            for step in row['checkpoints']:
                require(number(step['ms']) and prev < step['bytes'] <= s['bytes'])
                prev = step['bytes']
            require(prev == s['bytes'] and number(row['ms']) and
                    sum(v['ms'] for v in row['checkpoints']) <= row['ms']+.01)
        summary[host] = [[stats[m]['bytes'], mean(r['ms'] for r in runs if r['method'] == m)] for m in arms]
    require(stats['packed']['expertBytes'] == stats['palette']['expertBytes'])
    if 'simd' in stats:
        require(stats['simd'] == stats['packed'])
    summary['passes'] = all(
        rows[-1][1] < min(v[1] for v in (rows[:-1] if 'simd' in stats else rows[2:3]))
        and rows[-1][0] < rows[arms.index('compact')][0]
        for rows in (summary['node'], summary['chrome']))
    return summary


def report():
    results = {}
    for study in CASES:
        blob = (ROOT/'results'/f'chain-{study}.json').read_bytes()
        results[study] = summarize(json.loads(blob), study)
        results[study]['sha256'] = sha256(blob).hexdigest()
    return results


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, allow_nan=False))
