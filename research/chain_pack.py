"""Build a local prompt-specific Ergo prefill bundle. All tensors stay local."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
import subprocess
import tempfile
from pathlib import Path
import shutil
import struct
import time

import numpy as np

from pagemoe.core import attend, norm, relu2, residual, route
from pagemoe.pages import dense
from pagemoe.storage import REV, Shard, amazon
from pagemoe.suite import CASES
from research.expert_trial import PARTS, split
from research.fleet_trial import PROMPTS

SLOT = 524288
MAGIC = b'PMCHAIN1'


def palette(hist):
    return np.argsort(-hist.astype('i8'), kind='stable')[:15].astype('u1')


def encode(x, table):
    lookup = np.full(256, 15, 'u1')
    lookup[table] = np.arange(15)
    codes = lookup[x]
    return (codes[::2] | codes[1::2] << 4).tobytes() + x[codes == 15].tobytes()


def bf16(words):
    exp = ((words >> 7) & 255).astype('u1')
    table = palette(np.bincount(exp, minlength=256))
    sign = ((words & 127) | ((words >> 8) & 128)).astype('u1')
    return table.tobytes() + sign.tobytes() + encode(exp, table)


def compact(parts, active=None):
    """Same page layout as docs/expert-compact.mjs, split out the scale plane."""
    u, s, d, t = parts
    codes = np.empty((32, 8192), 'u1')
    codes[::2], codes[1::2] = d.T & 15, d.T >> 4
    live = (codes & 7) != 0
    keep = live.any(axis=1)
    if active is not None:
        keep &= active
    cols, sizes = [], []
    for j in np.flatnonzero(keep):
        mask = live[j]
        if 1024 + (int(mask.sum()) + 1)//2 < 4096:
            v = codes[j, mask]
            if len(v) % 2:
                v = np.append(v, np.uint8(0))
            data = np.packbits(mask, bitorder='little').tobytes() + (v[::2] | v[1::2] << 4).tobytes()
        else:
            data = (codes[j, ::2] | codes[j, 1::2] << 4).tobytes()
        cols.append(data)
        sizes.append(len(data))
    head = np.packbits(keep, bitorder='little').tobytes() + np.asarray(sizes, '<u2').tobytes()
    scales = np.concatenate([s[keep].ravel(), t.ravel() if sizes else t.ravel()[:0]])
    return head + u[keep].tobytes(), scales, b''.join(cols)


def is_expert(key):
    return '.e' in key and key.count('.') == 1


class Writer:
    def __init__(self, f, controls, dual=False, grouped=False):
        self.grouped = grouped
        self.groups = {}
        self.mirror = None
        self.neurons = 0
        self.run = None
        self.dual = dual
        self.f, self.controls = f, controls
        self.files = {}
        self.individual = 0

    def flush(self):
        if self.run:
            key, at, size, count, digest = self.run
            if count > 1:
                self.groups[str(at)] = [count, size, digest.hexdigest()]
            self.run = None

    def put(self, key, buf, kind=0):
        if not 0 < len(buf) <= SLOT:
            raise ValueError("invalid block length")
        if self.grouped:
            if self.run and (self.run[0] != key or self.run[2]+len(buf) > 2*SLOT):
                self.flush()
            if not self.run:
                self.run = [key, self.f.tell(), 0, 0, sha256()]
            self.run[2] += len(buf)
            self.run[3] += 1
            self.run[4].update(buf)
        self.files.setdefault(key, []).append([self.f.tell(), len(buf), sha256(buf).hexdigest(), kind])
        self.f.write(buf)
        if self.mirror is not None and not is_expert(key):
            self.mirror.put(key, buf, kind)

    def matrix(self, key, a):
        data = np.ascontiguousarray(a).ravel()
        if self.controls or self.dual:
            for start in range(0, data.size, SLOT//2):
                self.put(key + '.raw', data[start:start + SLOT//2].tobytes())
        for start in range(0, data.size, SLOT//2):
            v = data[start:start + SLOT//2]
            raw = v.tobytes()
            packed = bf16(v)
            if len(packed) < len(raw):
                self.put(key, packed, 1)
            else:
                self.put(key, raw)

    def expert(self, key, arrays, table, active=None):
        groups = split(arrays)
        pages = [compact(p, None if active is None else active[32*i:32*i+32])
                 for i, p in enumerate(groups)]
        self.neurons += sum((len(head)-4)//4098 for head, _, _ in pages)
        hist = np.bincount(np.concatenate([s for _, s, _ in pages]), minlength=256)
        own = palette(hist)
        self.individual += 15
        for p, (before, scales, after) in zip(groups, pages):
            raw = before + scales.tobytes() + after
            if self.controls:
                self.put(key + '.raw', b''.join(v.tobytes() for v in p))
                self.put(key + '.compact', raw)
            packed = before + encode(scales, table) + after
            self.individual += len(before) + len(after) + min(len(scales), len(encode(scales, own)))
            if len(packed) < len(raw):
                self.put(key, packed, 2)
            else:
                self.put(key, raw)

    def finish(self, ids, palettes, seal=None):
        self.flush()
        info = dict(ids=ids, revision=REV, files=self.files, palettes=palettes, groups=self.groups,
                                controls=self.controls, depth=len(palettes)+1, dual=self.dual or self.controls)
        if seal is not None:
            info['seal'] = seal
        index = json.dumps(info, separators=(',', ':')).encode()
        if len(index) > 16 << 20:
            raise ValueError('Index exceeds browser limit')
        self.f.write(index + sha256(index).digest() + struct.pack('<I', len(index)) + (b'PMUNION1' if seal is not None else MAGIC))
        return len(index) + 44


def prepare(path, ids, controls=False, *, depth=3, dual=False, grouped=False, union=None):
    if type(depth) is not int or not 3 <= depth <= 16 or not 1 <= len(ids) <= 8:
        raise ValueError('expected 3–16 blocks and 1–8 positions')
    t0 = time.monotonic()
    source = amazon(1)
    x = np.stack([source.get('tok_embeddings.weight', i) for i in ids])
    traffic = source.bytes
    refs, routes, palettes = [], [], {}
    with path.open('xb') as f, ThreadPoolExecutor(max_workers=3) as pool:
        writer = Writer(f, controls, dual, grouped)
        if union is not None:
            if dual or controls or not grouped:
                raise ValueError('Use a single grouped layout for specialization')
            writer.mirror = union
        writer.put('emb', x.astype('<f4').tobytes())
        for layer in range(depth):
            print('Preparing block', layer, flush=True)
            shard = Shard(f'https://huggingface.co/Amazon-FMR/Ergo/resolve/{REV}/'
                          f'model-{layer+2:05}-of-00065.safetensors', remote=True)
            base = f'layers.{layer}.'
            ff = 'feed_forward.'

            def get(name, idx=None):
                a = shard.get(base+name, idx)
                writer.put(str(layer)+'.'+name+('' if idx is None else str(idx)), a.astype('<f4').tobytes())
                return a

            def project(v, name, transpose=False):
                info = shard.info[base+name]
                if info['dtype'] != 'BF16':
                    raise ValueError(name)
                start, end = info['data_offsets']
                def read(i):
                    return shard.read(shard.base+i, min(32 << 20, end-i))
                blocks = pool.map(read, range(start, end, 32 << 20))
                a = np.frombuffer(b''.join(blocks), '<u2').reshape(info['shape'])
                if transpose:
                    a = a.T
                writer.matrix(f'{layer}.'+name, a)
                return v @ (a.astype('<u4') << 16).view('<f4').T

            h = norm(x, get('attention_norm.weight'))
            qkv = project(h, 'attention.wqkv.weight')
            a = attend(qkv, get('attention.q_norm.weight'), get('attention.k_norm.weight'),
                       64, 8, 1e-12, None if layer % 4 == 3 else 512, 1e6)[0]
            y = project(a, 'attention.wo.weight')
            x = residual(x, norm(y, get('post_attention_norm.weight')), get('post_attention_residual.scale'))
            h = norm(x, get('ffn_norm.weight'))
            if not layer:
                y = project(relu2(project(h, ff+'up.weight')), ff+'down.weight')
            else:
                gate = project(h, ff+'gate_kernel', True)
                # Use the same routing function with identity as the last linear map.
                idx, prob = route(gate, np.eye(256, dtype='f'), get(ff+'router_bias'), 8, np.sqrt(8))
                routes.append(idx.tolist())
                y = project(relu2(project(h, ff+'shared_up_proj', True)), ff+'shared_down_proj', True)
                y = norm(y, get(ff+'shared_expert_output_norm.scale'))
                experts = np.unique(idx).tolist()

                def fetch(e):
                    return [shard.get(base+ff+name, e) for name in PARTS]

                pending = [pool.submit(fetch, e) for e in experts[:3]]
                first = [pending.pop(0).result() for _ in range(2)]
                hist = sum(np.bincount(a[k].ravel(), minlength=256) for a in first for k in (1, 3))
                table = palette(hist)
                palettes[str(layer)] = table.tolist()
                for j, e in enumerate(experts):
                    weights = first.pop(0) if j < 2 else pending.pop(0).result()
                    if j+3 < len(experts):
                        pending.append(pool.submit(fetch, experts[j+3]))
                    writer.expert(f'{layer}.e{e}', weights, table)
                    pos, slots = np.nonzero(idx == e)
                    u, su, d, sd = weights
                    pre = dense(h[pos], u, su)
                    if union is not None:
                        # Keep uncertain signs. Independent replay must still match every bit.
                        keep = np.any(pre >= -1e-4, axis=0)
                        union.expert(f'{layer}.e{e}', weights, table, keep)
                    proj = dense(relu2(pre), d, sd)
                    y[pos] += norm(proj, get(ff+'expert_output_norm.scale', e))*prob[pos, slots, None]
                print(len(experts), 'experts', flush=True)
            x = residual(x, norm(y, get('post_ffn_norm.weight')), get('post_ffn_residual.scale'))
            refs.append(x.copy())
            traffic += shard.bytes
            print('Elapsed seconds', round(time.monotonic()-t0, 2), flush=True)
        meta = writer.finish(ids, palettes)
        if union is not None:
            union.palettes = palettes
            union.original_neurons = writer.neurons
        sizes = {k: sum(b[1] for b in blocks) for k, blocks in writer.files.items()}
        shared = sum(
            n for k, n in sizes.items() if '.e' in k and k.count('.') == 1)
        return refs, routes, dict(setupSeconds=time.monotonic()-t0, sourceBytes=traffic,
                                  bundleBytes=f.tell(), indexBytes=meta, individualScaleBytes=writer.individual,
                                  sharedScaleBytes=shared+15*(depth-1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('path', type=Path)
    prompts = {**PROMPTS, **CASES}
    p.add_argument('--study', choices=sorted(prompts), default='repeat')
    p.add_argument('--depth', type=int, choices=range(3, 17), default=3)
    p.add_argument('--adaptive', action='store_true', help='four positions, both dense layouts and grouped reads')
    p.add_argument('--fetch', action='store_true', required=True)
    p.add_argument('--run', action='store_true', help='run both schedules in Node and check every route')
    args = p.parse_args()
    if args.path.suffix != '.pmx' or args.path.exists() or not args.path.parent.is_dir():
        p.error('Choose a new .pmx path in an existing directory')
    if args.run and not shutil.which('node'):
        p.error('Install Node 22+ to use --run')
    need = (8 if args.adaptive else 6) + 2*(args.depth-3)
    if shutil.disk_usage(args.path.parent).free < need << 30:
        p.error(f'Allow {need} GiB free for the bank and disk reserve')
    # Publish only a completely written file. Linking refuses an existing
    # destination even if it appeared while downloading the checkpoint.
    with tempfile.TemporaryDirectory(dir=args.path.parent) as tmp:
        stage = Path(tmp)/'bundle.pmx'
        ids = prompts[args.study][:4 if args.adaptive else 5]
        _, routes, stats = prepare(stage, ids, depth=args.depth, dual=args.adaptive, grouped=args.adaptive)
        os.link(stage, args.path)
    print(json.dumps(stats, indent=2))
    if args.run:
        runner = Path(__file__).resolve().parents[1]/'tools'/'chain.mjs'
        methods = ['four', 'learn'] if args.adaptive else ['simdSerial', 'simd']
        output = subprocess.check_output(['node', str(runner), str(args.path.resolve()), *methods], text=True)
        trials = [json.loads(line) for line in output.splitlines()]
        if [r['method'] for r in trials] != methods:
            raise ValueError('Missing comparison')
        for row in trials:
            if [c['routes'] for c in row['checkpoints']] != [[], *routes]:
                raise ValueError('Route mismatch against NumPy')
            print(f"{row['method']}  {row['ms']/1000:.2f} s  {row['stats']['bytes']/1e9:.2f} GB read"
                  f"  {row['stats']['wasm']/(1<<20):.2f} MiB Wasm")
            if 'policy' in row:
                decision = row['policy']
                print('Dense', 'packed' if decision['packed'] else 'plain', 'queue', decision['queue'],
                      'calibration ms', round(decision['ms'], 2))
        print(f'All routes match NumPy. Both schedules returned identical bits at all {args.depth} blocks.')


if __name__ == '__main__':
    main()
