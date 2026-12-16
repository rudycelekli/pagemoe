"""Build and verify a fixed-prefix activation union against a full packed bank."""
import argparse
from functools import partial
from hashlib import sha256
from http.server import ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from threading import Thread
import time

import numpy as np

from pagemoe.storage import REV
from pagemoe.suite import CASES
from research.chain_pack import prepare, Writer
from research.chain_trial import check
from research.window_trial import Quiet

ROOT = Path(__file__).resolve().parents[1]
DEPTHS = {'compiler': 16, 'spanish': 8}
ARMS = ['reference', 'union', 'pipeline', 'forecast']


def node(path, method):
    data = subprocess.check_output(['node', str(ROOT/'tools/chain.mjs'), str(path), method], text=True)
    row = json.loads(data)
    if row['method'] != method or row['synthetic']:
        raise ValueError('Expected real Node output')
    return row


def build(folder, ids, depth):
    original, candidate = folder/'full.pmx', folder/'union.pmx'
    start = time.monotonic()
    with candidate.open('xb') as f:
        union = Writer(f, False, grouped=True)
        refs, routes, setup = prepare(original, ids, depth=depth, grouped=True, union=union)
        baseline = node(original, 'joined')
        hashes = check(baseline, routes)
        seal = [[step['hashes'], step['routes']] for step in baseline['checkpoints']]
        index = union.finish(ids, union.palettes, seal)
    replay = node(candidate, 'joined')
    check(replay, routes, hashes)
    setup.update(totalSeconds=time.monotonic()-start, unionBytes=candidate.stat().st_size,
                 unionIndexBytes=index, originalNeurons=union.original_neurons, unionNeurons=union.neurons,
                 referenceMs=baseline['ms'], replayMs=replay['ms'])
    print('Verified', setup, flush=True)
    return original, candidate, refs, routes, hashes, setup


def measure(root, study, depth):
    from playwright.sync_api import sync_playwright
    ids = CASES[study][:4]
    original, candidate, refs, routes, hashes, setup = build(root, ids, depth)
    arms = ARMS if study == 'compiler' else ARMS[2:]+ARMS[:2]
    order = arms + arms[::-1]
    result = dict(study=study, ids=ids, revision=REV, setup=setup, numpy=np.__version__,
                  commit=os.environ.get('GITHUB_SHA'), trials={'node': [], 'chrome': []})
    indexes = {}
    def record(host, arm, row):
        check(row, routes, hashes)
        slot = arm == 'reference'
        if indexes.setdefault(slot, row['index']) != row['index']:
            raise ValueError('Different index')
        row['arm'] = arm
        print(host, arm, round(row['ms']), row['stats'], flush=True)
        result['trials'][host].append(row)

    for arm in order:
        record('node', arm, node(original if arm == 'reference' else candidate,
                                 'joined' if arm in ('union', 'reference') else arm))
    with sync_playwright() as pw, ThreadingHTTPServer(('127.0.0.1', 0), partial(Quiet, directory=str(ROOT/'docs'))) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        browser = pw.chromium.launch(channel='chrome', headless=True)
        try:
            page = browser.new_page()
            page.goto(f'http://127.0.0.1:{server.server_port}/chain.mjs')
            page.set_content('<input type=file multiple>')
            page.set_input_files('input', [original, candidate])
            result['browser'] = page.evaluate('navigator.userAgent')
            result['browserSetupMs'] = page.evaluate("""async ()=>{
              const start=performance.now();
              const {openBank}=await import('./chain.mjs');
              window.api=await import('./adaptive-run.mjs');
              window.mod=await WebAssembly.compileStreaming(fetch('./adaptive.wasm'));
              window.banks=await Promise.all(Array.from(document.querySelector('input').files,openBank));
              return performance.now()-start;
            }""")
            for i, arm in enumerate(order):
                row = page.evaluate("""async arm=>{
                  const bank=banks[Number(arm!=='reference')];
                  const method=['union','reference'].includes(arm)?'joined':arm;
                  window.states=[];
                  const r=await api.runAdaptive(mod,bank,method,()=>{},xs=>states.push(xs));
                  return {...r,index:bank.digest};
                }""", arm)
                record('chrome', arm, row)
                if i == 0:
                    ys = np.array(page.evaluate('states.map(rows=>rows.map(row=>Array.from(row)))'))
                    err = np.sum((ys-refs)**2, axis=-1)/np.sum(np.square(np.array(refs, 'd')), axis=-1)
                    if not np.all(err < 1e-7):
                        raise ValueError('NumPy mismatch', err)
                    result['nmse'] = err.tolist()
        finally:
            browser.close()
            server.shutdown()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', choices=CASES, required=True)
    p.add_argument('--depth', type=int, choices=range(3, 17))
    p.add_argument('--fetch', action='store_true', required=True)
    dest = p.add_mutually_exclusive_group(required=True)
    dest.add_argument('--record', type=Path)
    dest.add_argument('--save', type=Path)
    args = p.parse_args()
    target = args.record or args.save
    depth = args.depth or DEPTHS.get(args.study, 5)
    if args.record and (args.study not in DEPTHS or depth != DEPTHS[args.study]):
        p.error('Use a registered study and depth for --record')
    if args.save and args.save.suffix != '.pmx':
        p.error('Use a .pmx destination')
    if target.exists() or not target.parent.is_dir() or not shutil.which('node'):
        p.error('Choose a new file in an existing directory and install Node 22+')
    need = 3*depth+3
    if shutil.disk_usage(target.parent).free < need << 30:
        p.error(f'Allow {need} GiB for both temporary banks and reserve')
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        if args.save:
            _, candidate, *_ = build(Path(tmp), CASES[args.study][:4], depth)
            os.link(candidate, args.save)
        else:
            result = measure(Path(tmp), args.study, depth)
            data = json.dumps(result, separators=(',', ':'), allow_nan=False).encode()
            with target.open('xb') as f:
                f.write(data)
            print(sha256(data).hexdigest())


if __name__ == '__main__':
    main()
