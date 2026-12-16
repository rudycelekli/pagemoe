"""Reconstruct all matched comparisons. Reject incomplete or inconsistent observations."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

from pagemoe.storage import REV
from pagemoe.suite import CASES
from research.chain_report import number, digest
from research.chain_trial import check
from research.union_trial import ARMS, DEPTHS
from research.live_union_trial import METHODS, TEXTS, TOKENIZER

ROOT = Path(__file__).resolve().parents[1]


def require(ok):
    if not ok:
        raise ValueError('Inconsistent union observation')


def top8(rows):
    return len(rows) == 4 and all(len(row) == len(set(row)) == 8 and
                                  all(type(i) is int and 0 <= i < 256 for i in row) for row in rows)


def summary(d, study):
    depth = DEPTHS[study]
    ids = CASES[study][:4]
    arms = ARMS if study == 'compiler' else ARMS[2:]+ARMS[:2]
    require(d['study'] == study and d['ids'] == ids and d['revision'] == REV)
    require(len(d['nmse']) == depth and all(len(v) == 4 and all(
        type(t) in (int, float) and 0 <= t < 1e-7 for t in v) for v in d['nmse']))
    setup, trials = d['setup'], d['trials']
    require(set(trials) == {'node', 'chrome'})
    require(all(number(setup[k]) for k in ['originalNeurons', 'unionNeurons', 'setupSeconds',
                'sourceBytes', 'indexBytes', 'unionIndexBytes', 'bundleBytes', 'unionBytes',
                'referenceMs', 'replayMs']))
    require(setup['totalSeconds'] >= setup['setupSeconds']+(setup['referenceMs']+setup['replayMs'])/1000)
    ref = next(row for row in trials['node'] if row['arm'] == 'reference')
    routes = [step['routes'] for step in ref['checkpoints'][1:]]
    require(len(routes) == depth-1 and all(map(top8, routes)))
    hashes = check(ref, routes)
    require(all(digest(h) for layer in hashes for h in layer))
    queues = [sorted(set(sum(rows, []))) for rows in routes]
    scans = sum(map(len, queues))
    require(setup['unionNeurons'] <= setup['originalNeurons'] <= 4096*scans)
    # The previous pilot is independent of the new reference and compiler.
    prior = json.loads((ROOT/'docs/adaptive-ergo.json').read_text())[study]
    require(prior['ids'] == ids and prior['hashes'] == hashes[:prior['depth']]
            and prior['routes'] == routes[:prior['depth']-1])
    result = dict(depth=depth, ids=ids, routes=routes, hashes=hashes, setup=setup,
                  scans=scans, worst=max(map(max, d['nmse'])), commit=d['commit'])
    banks = {}
    predictions = None
    for host, rows in trials.items():
        require([r['arm'] for r in rows] == arms+arms[::-1])
        for row in rows:
            check(row, routes, hashes)
            arm, stats = row['arm'], row['stats']
            full = arm == 'reference'
            require(row['method'] == ('joined' if arm in ARMS[:2] else arm))
            if host == 'node':
                require(row['ids'] == ids and row['synthetic'] is False and number(row['peakRSSKiB']))
            require(number(row['ms']) and stats['wasm'] == 2818048 and stats['scans'] == scans)
            require(all(type(stats[k]) is int and stats[k] > 0 for k in
                        ('bytes', 'reads', 'expertBytes', 'denseBytes')))
            require(stats['denseBytes'] == ref['stats']['denseBytes'])
            require(stats['bytes']-stats['expertBytes'] == ref['stats']['bytes']-ref['stats']['expertBytes'])
            size, meta = ('bundleBytes','indexBytes') if full else ('unionBytes','unionIndexBytes')
            require(stats['bytes'] == setup[size]-setup[meta])
            cost = row['index'], stats['bytes'], stats['reads']
            require(digest(row['index']) and banks.setdefault(full, cost) == cost)
            prev = 0
            for step in row['checkpoints']:
                require(number(step['ms']) and prev < step['bytes'] <= stats['bytes'])
                prev = step['bytes']
            require(prev == stats['bytes'] and sum(s['ms'] for s in row['checkpoints']) <= row['ms']+.01)
            if arm == 'forecast':
                guesses = stats['predictions']
                if predictions is None:
                    predictions = guesses
                require(len(guesses) == depth-1 and guesses == predictions)
                blocked = 0
                for i, (g, queue) in enumerate(zip(guesses, queues), 1):
                    require(type(g['id']) is int and 0 <= g['id'] < 32 and g['layer'] == i)
                    rank = queue.index(g['id']) if g['id'] in queue else -1
                    require(g['rank'] == rank and g['issued'] is (rank >= 0))
                    blocked += max(0, rank)
                require(stats['prefetches'] == scans-blocked)
            elif arm == 'pipeline':
                require(stats['predictions'] == [] and stats['prefetches'] == scans)
            else:
                require('predictions' not in stats and 'prefetches' not in stats)
        table = {}
        for arm in ARMS:
            pair = [r for r in rows if r['arm'] == arm]
            stats = pair[0]['stats']
            table[arm] = dict(ms=mean(r['ms'] for r in pair), times=[r['ms'] for r in pair],
                              bytes=stats['bytes'], expertBytes=stats['expertBytes'], reads=stats['reads'])
        base, union, pipeline, forecast = [table[a]['ms'] for a in ARMS]
        result[host] = dict(table=table, layout=1-union/base, prediction=1-forecast/min(union, pipeline))
    result['predictions'] = predictions
    return result


def live(d):
    require(d['tokenizer'] == TOKENIZER and d['revision'] == REV and len(d['ids']) == len(TEXTS))
    require(all(ids[0] == 2 and len(ids)>1 for ids in d['ids']) and top8(d['routes']))
    require([r['expert'] for r in d['experts']] == sorted(set(sum(d['routes'], []))))
    costs = {m:[] for m in METHODS}
    first = {m:0 for m in METHODS}
    total = {m:0 for m in METHODS}
    for r in d['experts']:
        require(r['callers'] == [i for i, row in enumerate(d['routes']) if r['expert'] in row])
        require(number(r['buildMs']) and 0 < r['bytes'] <= r['fileBytes'] == 17825792)
        rows = r['rows']
        require([v['method'] for v in rows] == sum((METHODS[i:]+METHODS[:i] for i in [0,1,2,3,0]), []))
        require(all(number(v['ms']) and 0 <= v['worst'] < 1e-7 and digest(v['hash']) for v in rows))
        require(len({v['hash'] for v in rows if v['method']!='direct'}) == 1)
        require(len({v['hash'] for v in rows if v['method']=='direct'}) == 1)
        for m in METHODS:
            times = [v['ms'] for v in rows if v['method']==m]
            costs[m].append(median(times[1:]))
            first[m] += times[0]
            total[m] += sum(times) + (0 if m=='direct' else r['buildMs'])
    tiled = sum(r.get('tileMs',0) for r in d['experts'])
    build = sum(r['buildMs'] for r in d['experts'])
    if tiled:
        require(all(number(r['tileMs']) for r in d['experts']))
        for m in ['lookup', 'mapped']:
            total[m] += tiled-build
    return dict(count=len(d['experts']), tiled=tiled, warm={k:sum(v) for k,v in costs.items()}, first=first,
                total=total, build=sum(r['buildMs'] for r in d['experts']),
                payload=sum(r['bytes'] for r in d['experts']), full=sum(r['fileBytes'] for r in d['experts']),
                wins={k:sum(a<b for a,b in zip(costs['mapped'],v)) for k,v in costs.items() if k!='mapped'})


def demand(d, previous, admission=False):
    from research.demand_trial import BUDGET
    require(d['budget']==BUDGET and d['revision']==REV and d['ids']==previous['ids'])
    require(len(d['routes'])==sum(map(len,d['ids'])))
    for row in d['routes']:
        require(top8([row]*4))
    last = []
    for ids in d['ids']:
        last.append((last[-1]+1 if last else 0)+len(ids)-1)
    require([d['routes'][i] for i in last]==previous['routes'])
    require([r['expert'] for r in d['experts']]==[r['expert'] for r in previous['experts']])
    out = {}
    for k in ['repeat','stream']:
        times = dict(direct=0, mapped=0, demand=0)
        if admission:
            times.update(ordered=0, adaptive=0)
        hits = formed = calls = peak = 0
        actions = dict(bypass=0, build=0, reuse=0)
        for e in d['experts']:
            loc = [i for i,r in enumerate(d['routes']) if e['expert'] in r]
            require(loc==e['locations'])
            t = e[k]
            require(number(t['construct']) and number(t['tile']))
            times['demand'] += t['construct']
            times['mapped'] += t['tile']
            if admission:
                require(number(t['admission']))
                times['adaptive'] += t['admission']
                retained = 0
            require(len(t['rows'])==(5 if k=='repeat' else len(loc)))
            prev = 0
            for r in t['rows']:
                require(digest(r['hash']) and 0<=r['error']<1e-7)
                require(0<=r['active']<=4096 and r['active']*4096<=r['bytes']<=17825792)
                require(0<=r['retained']<=BUDGET and 0<=r['formed']<=17825792)
                require(r['retained']==(r['formed'] if 0<r['formed']<=BUDGET else prev))
                if r['active']:
                    require(r['bytes']>0 and max(r['formed'],r['retained'])>=r['bytes'])
                if admission:
                    a = r['decision']
                    require(a['active']==r['active'] and 0<=a['retained']<=BUDGET)
                    if a['formed']:
                        require(not a.get('bypass') and a['formed']==a['retained']==r['bytes'])
                        actions['build'] += 1
                    else:
                        require(a['retained']==retained)
                        if a.get('bypass'):
                            actions['bypass'] += 1
                        else:
                            require(retained>=r['bytes'])
                            actions['reuse'] += 1
                    retained = a['retained']
                prev = r['retained']
                peak = max(peak,prev)
                calls += 1
                hits += int(r['formed']==0 and r['active']>0)
                formed += r['formed']
                for m in times:
                    require(number(r[m]))
                    times[m]+=r[m]
            if k=='repeat':
                require(len({r['hash'] for r in t['rows']})==1)
        out[k] = dict(times=times, calls=calls, hits=hits, formed=formed, peak=peak)
        if admission:
            out[k]['actions'] = actions
    return out


def report():
    panel = {}
    for key in [*DEPTHS, 'live', 'tile', 'demand', 'admission']:
        raw = (ROOT/'results'/f'union-{key}.json').read_bytes()
        data = json.loads(raw)
        if key in DEPTHS:
            row = summary(data, key)
        elif key in ('demand','admission'):
            row = demand(data, original, key=='admission')
        else:
            if key=='live':
                original = data
            else:
                require(data['routes']==original['routes'] and data['ids']==original['ids'])
            row = live(data)
            require(bool(row['tiled']) == (key=='tile'))
        panel[key] = dict(row, sha256=sha256(raw).hexdigest())
    return panel


if __name__ == '__main__':
    print(json.dumps(report(), indent=2, allow_nan=False))
