"""Reconstruct decisions, identity checks, charged overhead and paired comparisons."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from pagemoe.storage import REV
from pagemoe.suite import CASES
from research.chain_report import digest, number, require
from research.chain_trial import DEEP, FIXED, check, sequence_for
from research.fleet_trial import PROMPTS

ROOT = Path(__file__).resolve().parents[1]
ORDER = {'calibrate': ['learn'], 'story': ['four', 'reuse', 'joined', 'joined', 'reuse', 'four']}


def validate_policy(row, prior):
    p = row['policy']
    require(set(p['choices']) == {'dense', 'queue'})
    if row['method'] == 'reuse':
        require(p['choices'] == prior and p['trained'] == [] and p['ms'] == p['bytes'] == 0)
    else:
        require(p['trained'] == ['dense', 'queue'] and number(p['ms']) and number(p['bytes']))
    for key, choice in p['choices'].items():
        pairs = choice['pairs']
        require(len(pairs) == 3 and all(len(v) == 2 and all(map(number, v)) for v in pairs))
        ratio = median(b/a for a, b in pairs)
        require(choice['ratio'] == ratio and choice['save'] is (ratio <= 1.03))
        require(p['packed' if key == 'dense' else 'queue'] is choice['save'])
    require(p['bytes'] < row['stats']['bytes'] and p['ms'] < row['ms'])


def summarize(d, study, prior=None):
    ids = (PROMPTS['repeat'] if study == 'calibrate' else CASES[study])[:4]
    depth = DEEP.get(study, 3 if study == 'calibrate' else 5)
    order = ORDER[study] if study in ORDER else sequence_for(study)
    require(d['study'] == study and d['ids'] == ids and d['revision'] == REV)
    require(len(d['nmse']) == depth and all(len(v) == len(ids) and all(
        type(x) in (int, float) and 0 <= x < 1e-7 for x in v) for v in d['nmse']))
    require(all(number(d['setup'][k]) for k in ('indexBytes', 'sourceBytes', 'setupSeconds', 'bundleBytes')))
    trials = d['trials']
    require(set(trials) == {'node', 'chrome'})
    ref = trials['node'][0]
    require(digest(ref['index']) and len(ref['checkpoints']) == depth)
    routes = [s['routes'] for s in ref['checkpoints'][1:]]
    for layer in routes:
        require(len(layer) == len(ids))
        for row in layer:
            require(len(row) == len(set(row)) == 8 and all(type(i) is int and 0 <= i < 256 for i in row))
    hashes = check(ref, routes)
    require(all(digest(h) for r in hashes for h in r))
    scans = sum(len(Counter(sum(r, []))) for r in routes)
    summary = dict(depth=depth, ids=ids, hashes=hashes, routes=routes, setup=d['setup'],
                   worst=max(map(max, d['nmse'])), scans=scans)
    costs = {}
    for host, rows in trials.items():
        require([r['method'] for r in rows] == order)
        for r in rows:
            check(r, routes, hashes)
            if host == 'node':
                require(r['ids'] == ids and r['index'] == ref['index'] and not r['synthetic'])
            s = r['stats']
            require(s['wasm'] == 2818048 and number(r['ms']) and all(
                type(s[k]) is int and s[k] > 0 for k in ('bytes','denseBytes','expertBytes','reads','scans')))
            require(s['bytes'] > s['denseBytes'] + s['expertBytes'])
            prev = 0
            for step in r['checkpoints']:
                require(number(step['ms']) and prev < step['bytes'] <= s['bytes'])
                prev = step['bytes']
            require(prev == s['bytes'] and sum(v['ms'] for v in r['checkpoints']) <= r['ms']+.01)
            m = r['method']
            if m in ('auto', 'learn', 'reuse'):
                validate_policy(r, prior[host] if prior else None)
                queued, packed = r['policy']['queue'], r['policy']['packed']
            else:
                require('policy' not in r)
                queued, packed = not m.endswith('Serial'), not m.startswith('plain')
            require(s['scans'] == (scans if queued else (depth-1)*32))
            base_bytes = s['bytes']-r.get('policy', {}).get('bytes', 0)
            require(costs.setdefault((queued, packed), base_bytes) == base_bytes)
            if m.startswith('plain'):
                require(s['denseBytes'] == (2624+1096*(depth-1))*524288)
        table = {}
        for method in dict.fromkeys(order):
            group = [r for r in rows if r['method'] == method]
            table[method] = dict(ms=mean(r['ms'] for r in group),
                                 reads=mean(r['stats']['reads'] for r in group),
                                 bytes=mean(r['stats']['bytes'] for r in group))
        policies = [r['policy'] for r in rows if 'policy' in r]
        metrics = dict(table=table, profiles=policies)
        if study in ('math', 'spanish'):
            best = min((m for m in FIXED if m not in ('auto','simd')), key=lambda m: table[m]['ms'])
            metrics.update(best=best, regret=table['auto']['ms']/table[best]['ms']-1,
                           kernel=1-table['four']['ms']/table['simd']['ms'])
        elif study == 'story':
            a, b, c = (table[m] for m in ('four','joined','reuse'))
            require(a['bytes'] == b['bytes'] and b['reads'] < a['reads'])
            metrics.update(grouping=1-b['ms']/a['ms'], transfer=1-c['ms']/b['ms'],
                           changed=not (policies[0]['packed'] and policies[0]['queue']))
        summary[host] = metrics
    return summary


def report(transfer=True):
    panel = {}
    for study in list(DEEP)+(['transfer'] if transfer else []):
        raw = (ROOT/'results'/f'adaptive-{study}.json').read_bytes()
        d = json.loads(raw)
        if study == 'transfer':
            panel['calibrate'] = summarize(d['calibrate'], 'calibrate')
            prior = {h: panel['calibrate'][h]['profiles'][0]['choices'] for h in ('node','chrome')}
            panel['story'] = summarize(d['story'], 'story', prior)
            require(d['calibrate']['commit'] == d['story']['commit'])
            study = 'story'
        else:
            panel[study] = summarize(d, study)
        panel[study]['sha256'] = sha256(raw).hexdigest()
    return panel


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, allow_nan=False))
