"""Paired raw, compact and shared-bank comparisons in Node and Chrome."""
import argparse
from functools import partial
from hashlib import sha256
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from threading import Thread

import numpy as np

from pagemoe.storage import REV
from pagemoe.suite import CASES
from research.chain_pack import prepare
from research.fleet_trial import PROMPTS
from research.window_trial import Quiet

ARMS = ['rawSerial', 'rawQueue', 'compact', 'palette', 'packedSerial', 'packed']


FOLLOW = ['compact', 'palette', 'packed', 'simd']
STUDIES = {**PROMPTS, 'python': CASES['python']}


def order_for(study):
    if study in ('repeat', 'seed'):
        return ARMS if study == 'repeat' else ARMS[3:]+ARMS[:3]
    return FOLLOW if study == 'python' else FOLLOW[2:]+FOLLOW[:2]


def check(trial, routes, hashes=None):
    steps = trial['checkpoints']
    if [s['layer'] for s in steps] != list(range(len(routes)+1)) or [s['routes'] for s in steps] != [[], *routes]:
        raise ValueError('route mismatch')
    actual = [s['hashes'] for s in steps]
    if (any(len(row) != len(routes[0]) or any(len(h) != 64 for h in row) for row in actual)
            or (hashes is not None and actual != hashes)):
        raise ValueError('changed layer output')
    if not 0 < trial['stats']['wasm'] <= 3 << 20:
        raise ValueError('Wasm budget exceeded')
    return actual


DEEP = {'math': 5, 'spanish': 5, 'compiler': 8}
FIXED = ['simd', 'four', 'plain', 'auto', 'fourSerial', 'plainSerial']


def sequence_for(study):
    if study == 'compiler':
        return ['simd', 'auto', 'four']
    if study in DEEP:
        order = FIXED if study == 'math' else FIXED[3:] + FIXED[:3]
    else:
        order = order_for(study)
    return order + order[::-1]


def run(root, study, pw, transfer=None):
    deep = study in DEEP
    ids = CASES[study][:4] if deep else None if transfer else STUDIES[study][:5]
    if transfer:
        ids = (PROMPTS['repeat'] if study=='calibrate' else CASES['story'])[:4]
    path = root/'pilot.pmx'
    if transfer:
        refs, routes, setup = prepare(path, ids, depth=3 if study=='calibrate' else 5, dual=True, grouped=True)
    else:
        refs, routes, setup = prepare(path, ids, controls=not deep, depth=DEEP.get(study, 3), dual=deep)
    print('Prepared', setup, 'routes', routes, flush=True)
    results = dict(study=study, ids=ids, revision=REV, setup=setup, numpy=np.__version__,
                   machine=platform.machine(), commit=os.environ.get('GITHUB_SHA'), trials={})
    flags = []
    if transfer:
        sequence = ['learn'] if study == 'calibrate' else ['four','reuse','joined','joined','reuse','four']
        flags = ['--save-profile' if study=='calibrate' else '--profile', str(root/'local.json')]
    else:
        sequence = sequence_for(study)
    trials = results['trials']['node'] = []
    lines = subprocess.check_output(['node', 'tools/chain.mjs', str(path), *sequence, *flags], text=True)
    hashes = None
    for line in lines.splitlines():
        row = json.loads(line)
        print('node', row['method'], row['ms'], row['stats'], flush=True)
        hashes = check(row, routes, hashes)
        trials.append(row)
    if [r['method'] for r in trials] != sequence:
        raise ValueError('missing Node result')
    with ThreadingHTTPServer(('127.0.0.1', 0), partial(Quiet, directory='docs')) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(channel='chrome', headless=True)
        try:
            page = browser.new_page()
            page.goto(f'http://127.0.0.1:{server.server_port}/chain.mjs')
            page.set_content('<input type=file>')
            page.set_input_files('input', path)
            results['browser'] = page.evaluate('navigator.userAgent')
            results['browserSetupMs'] = page.evaluate("""async ()=>{
              const start=performance.now();
              window.api=await import('./chain.mjs');
              window.deep=await import('./adaptive-run.mjs');
              window.adaptive=await WebAssembly.compileStreaming(fetch('./adaptive.wasm'));
              window.bank=await api.openBank(document.querySelector('input').files[0]);
              window.mod=await WebAssembly.compileStreaming(fetch('./chain.wasm'));
              window.simd=await WebAssembly.compileStreaming(fetch('./chain-fast.wasm'));
              return performance.now()-start;
            }""")
            if page.evaluate('bank.digest') != trials[0]['index']:
                raise ValueError('bank mismatch')
            if transfer and study!='calibrate':
                page.evaluate('profile=>{window.prior=profile}', transfer['profile'])
            trials = results['trials']['chrome'] = []
            for i, method in enumerate(sequence):
                row = page.evaluate("""async method=>{
                    window.states=[];
                    if(deep.variants.includes(method))
                      return deep.runAdaptive(adaptive,bank,method,()=>{},xs=>states.push(xs),window.prior);
                    const fast=method==='simd';
                    const r=await api.execute(fast?simd:mod,bank,fast?'packed':method,()=>{},xs=>states.push(xs));
                    return {...r,method};
                }""", method)
                print('Chrome', method, row['ms'], row['stats'], flush=True)
                check(row, routes, hashes)
                trials.append(row)
                if i == 0:
                    ys = np.array(page.evaluate('states.map(rows=>rows.map(row=>Array.from(row)))'))
                    err = np.sum((ys-refs)**2, axis=-1)/np.sum(np.square(np.array(refs, 'd')), axis=-1)
                    if not np.all(err < 1e-7):
                        raise ValueError('NumPy mismatch', err)
                    results['nmse'] = err.tolist()
        finally:
            browser.close()
            server.shutdown()
    if transfer:
        if study == 'calibrate':
            transfer['profile'] = trials[0]['policy']['choices']
        path.unlink()
    return results


def main():
    from playwright.sync_api import sync_playwright
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', choices=['repeat', 'seed', 'python', 'train', 'transfer', *DEEP], required=True)
    p.add_argument('--record', type=Path, required=True)
    p.add_argument('--fetch', action='store_true', required=True)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        if args.study == 'transfer':
            transfer = {'start': True}
            result = {k: run(Path(tmp), k, pw, transfer) for k in ('calibrate', 'story')}
        else:
            result = run(Path(tmp), args.study, pw)
    data = json.dumps(result, separators=(',', ':'), allow_nan=False).encode()
    args.record.write_bytes(data)
    print(sha256(data).hexdigest())


if __name__ == '__main__':
    main()
