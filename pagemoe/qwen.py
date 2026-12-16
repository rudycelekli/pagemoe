"""Greedy, packed CPU inference for pinned Qwen and Llama-family models."""

import hashlib
import http.client
import json
import mmap
import os
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

from .adapters import MODELS
from .core import norm
from .resources import local_file

DEFAULT = MODELS["qwen3"]
BASE, FILES = DEFAULT.base, DEFAULT.files


def ranges(url, size, in_ram=False, destination=None):
    """Retry bounded, exact ranges. The caller still verifies the complete SHA-256."""
    from .resources import memory_available, MIB

    for start in range(0, size, 32*MIB):
        if destination is not None:
            import shutil
            from .resources import RESERVE

            if shutil.disk_usage(destination).free < (size-start)+RESERVE:
                raise ValueError("free disk space fell below the requested download and reserve")
        if in_ram and memory_available() < 1024*MIB:
            raise MemoryError("insufficient headroom during download, use --cache")
        end = min(start+32*MIB, size)-1
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
                with urllib.request.urlopen(req, timeout=120) as response:
                    expected = f"bytes {start}-{end}/{size}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError("inconsistent range")
                    chunk = response.read(end-start+1)
                    if len(chunk) != end-start+1:
                        raise ValueError("short weight download")
                break
            except (OSError, ValueError, http.client.IncompleteRead):
                if attempt == 2:
                    raise ValueError(f"download failed at byte {start}") from None
                time.sleep(2**attempt)
        yield start, chunk


def checked(name, root=None, spec=DEFAULT):
    n, digest = spec.files[name]
    if root is None:
        buf = bytearray(n)
        if n >= 4 << 30:
            for start, chunk in ranges(spec.base + name, n, in_ram=True):
                memoryview(buf)[start:start+len(chunk)] = chunk
        else:
            with urllib.request.urlopen(spec.base + name, timeout=180) as response:
                offset = 0
                while offset < n:
                    chunk = response.read(min(1 << 20, n - offset))
                    if not chunk or len(chunk) > n - offset:
                        raise ValueError("short weight download")
                    buf[offset : offset + len(chunk)] = chunk
                    offset += len(chunk)
    else:
        with local_file(root, name).open("rb") as f:
            buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if len(buf) != n or hashlib.sha256(buf).hexdigest() != digest:
        raise ValueError(f"wrong revision or corrupt {name}")
    return buf


def expand(x):
    return (x.astype("<u4") << 16).view("<f4")


def decode_rows(p, s, b, bits=4, fp16=False):
    def unpack(t):
        return t.view("<f2").astype("f") if fp16 else expand(t)

    if bits == 8:
        q = p
    elif bits == 4:
        q = np.empty((len(p), p.shape[1] * 2), "u1")
        q[:, ::2] = p & 15
        q[:, 1::2] = p >> 4
    else:
        raise ValueError("unsupported affine bit width")
    return (q.reshape(len(p), -1, 64) * unpack(s)[:, :, None] + unpack(b)[:, :, None]).reshape(
        len(p), -1
    )


def rotate(x, cosine, sine):
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate((a * cosine - b * sine, b * cosine + a * sine), axis=-1)


class Decoder:
    window = None
    readers = 0
    adaptive = None
    resources = None
    lookup = False
    lookup_stats = None
    draft = scan_cost = spec_stats = None
    pricing = draft_prefill = False

    def accelerate(self, *, resident_mib=0, draft=None, draft_tokens=5, fixed=False, prefill=False):
        from .residency import Residency

        if prefill and draft is None:
            raise ValueError("prefill verification requires a draft decoder")
        if resident_mib and not self.window:
            raise ValueError("residency requires a local weight window")
        if draft is not None:
            if (self.lookup or self.tile < 2 or draft is self or draft.tile < 1
                    or self.spec.tokenizer != draft.spec.tokenizer or self.spec.eos != draft.spec.eos):
                raise ValueError("draft must have compatible token IDs, a separate decoder and no lookup")
            if type(draft_tokens) is not int or not 1 <= draft_tokens <= 7:
                raise ValueError("draft length must be between 1 and 7")
        if self.window:
            self.window.residency = Residency(resident_mib) if resident_mib else None
        self.draft, self.draft_tokens, self.fixed_draft = draft, draft_tokens, fixed
        self.draft_prefill = prefill
        self.scan_cost = self.spec_stats = None


    def close(self):
        if self.window is not None:
            self.window.close()

    def __init__(self, root=None, spec=DEFAULT, *, tile=8, window_mib=0, lookup=False, readers=0, adaptive=False, auto=False):
        from tokenizers import Tokenizer

        from . import _cpu

        if auto:
            from .resources import ResourcePolicy

            if root is None or readers or window_mib or tile != 8:
                raise ValueError("auto sizing requires local files and no fixed tile, readers or window")
            self.resources = ResourcePolicy(spec)
            tile, window_mib, adaptive = self.resources.tile, self.resources.mib, True
        if type(tile) is not int or not 0 <= tile <= 64:
            raise ValueError("use a prompt tile size from 1 to 64, or 0 for the original kernel")
        if type(window_mib) is not int or window_mib < 0 or (window_mib and root is None):
            raise ValueError("use a nonnegative weight window with a local directory or cache")
        if lookup and tile < 2:
            raise ValueError("lookup needs a tile width of at least two")
        if type(readers) is not int or not 0 <= readers <= 16 or (readers and not window_mib):
            raise ValueError("use 1–16 readers with a positive weight window, or 0 for standard reads")
        if readers > getattr(_cpu, "MAX_READERS", 0):
            raise ValueError("parallel readers require macOS or a Linux PAGEMOE_OPENMP=1 build")
        if adaptive:
            from .adaptive import AdaptiveReads

            if readers or not window_mib:
                raise ValueError("adaptive mode requires a weight window and no fixed readers")
            self.adaptive = AdaptiveReads(getattr(_cpu, "MAX_READERS", 0))
        self.readers = readers
        self.lookup = lookup
        self.tile = tile
        self.spec = spec
        self.fp16 = spec.arch != "qwen3"
        self.affine = _cpu.affine
        self.parallel = True
        if root is None:
            from .resources import memory_available, MIB

            if spec.weight_bytes + 1536*MIB > memory_available():
                raise ValueError("insufficient estimated RAM for --fetch, use a local --cache")
        self.tokenizer = Tokenizer.from_buffer(bytes(checked("tokenizer.json", root, spec)))
        if window_mib:
            from .window import WeightWindow

            self.window = WeightWindow(root, spec, window_mib)
            self.w = self.window.vectors
            return
        self.w = {}
        for name in spec.weight_files:
            self._map_shard(checked(name, root, spec))

    def _map_shard(self, data):
        base = int.from_bytes(data[:8], "little") + 8
        for key, t in json.loads(data[8:base]).items():
            if key == "__metadata__":
                continue
            if key in self.w:
                raise ValueError(f"duplicate tensor across shards: {key}")
            a, b = t["data_offsets"]
            view = memoryview(data)[base + a : base + b]
            if t["dtype"] == "U32":
                x = np.frombuffer(view, "u1").reshape(t["shape"][0], -1)
            else:
                if t["dtype"] != ("F16" if self.fp16 else "BF16"):
                    raise ValueError(f"unexpected dtype for {key}")
                x = np.frombuffer(view, "<u2").reshape(t["shape"])
                if x.ndim == 1:
                    x = x.view("<f2").astype("f") if self.fp16 else expand(x)
            self.w[key] = x

    def tensors(self, name):
        return tuple(self.w[name + "." + s] for s in ("weight", "scales", "biases"))

    def linear(self, x, name, *, top1=False, readers=None):
        readers = self.readers if readers is None else readers
        rows = len(x) if x.ndim == 2 else 1
        if not 1 <= rows <= (self.tile or 1):
            raise ValueError("input exceeds the configured tile size")
        value = np.ascontiguousarray(x, "f")

        def apply(p, s, b):
            return self.affine(value, p, s, b, self.parallel, self.spec.bits, self.fp16,
                               rows if self.tile else 0)

        if self.window is not None:
            def reader(parts, start, n):
                from . import _cpu

                width = value.size // rows
                strides = [width*self.spec.bits//8, width//32, width//32]
                if [p[2] for p in parts] != strides:
                    raise ValueError("inconsistent packed row stride")
                offsets = [a+start*stride for a, _, stride, _ in parts]
                splits = min(n, readers) if self.parallel and n >= 512 else 1
                data = _cpu.read_affine(value, self.window.buffer, parts[0][3].fileno(),
                                        n, *offsets, self.spec.bits, self.fp16,
                                        rows if self.tile else 0, splits)
                return data, 3*splits

            reduce = top1 and name + ".bias" not in self.w
            def calibrate(views, size, read_s):
                x = value.reshape(rows, -1)
                width = min(5, rows)
                start = time.perf_counter()
                self.affine(x[0], *views, self.parallel, self.spec.bits, self.fp16, 1)
                mid = time.perf_counter()
                self.affine(x[:width], *views, self.parallel, self.spec.bits, self.fp16, width)
                self.scan_cost.record(size, read_s, mid-start, time.perf_counter()-mid, width)

            probe = (self.scan_cost, calibrate) if self.pricing and rows > 1 else None
            y = self.window.project(name, rows, apply, top1=reduce,
                                    reader=reader if readers else None, probe=probe)
            if reduce:
                return y
        else:
            y = np.frombuffer(apply(*self.tensors(name)), dtype="f")
        if x.ndim == 2:
            y = y.reshape(rows, -1)
        bias = self.w.get(name + ".bias")
        if bias is not None:
            y = y + bias
        if top1:
            if not np.isfinite(y).all():
                raise ArithmeticError("nonfinite logits")
            return y.reshape(rows, -1).argmax(axis=1)
        return y

    def ids(self, prompt):
        return self.tokenizer.encode(self.spec.chat(prompt), add_special_tokens=False).ids

    def allocate(self, length):
        c = self.spec
        if self.resources:
            from .resources import memory_available, MIB

            if length*c.kv_bytes + 128*MIB > memory_available():
                raise ValueError("KV allocation exceeds estimated free memory, reduce input length or --tokens")
        return np.empty((c.layers, 2, length, c.kv, c.dim), "f")

    def step(self, token, pos, kv, predict):
        return self._chunk([token], pos, kv, predict)

    def step_many(self, tokens, positions, caches):
        """One token per request, with private attention and shared weight reads."""
        if (len(tokens) != len(positions) or len(tokens) != len(caches)
                or len({id(c) for c in caches}) != len(caches)):
            raise ValueError("each request must have one position and its own KV")
        return self._chunk(tokens, 0, None, True, lanes=list(zip(positions, caches)))

    def _chunk(self, tokens, start, kv, predict, *, lanes=None, greedy_rows=False, tail=None,
               layer=None, hidden=None):
        """Project consecutive positions or one position per independent request."""
        c = self.spec
        n = len(tokens)
        if self.resources:
            self.resources.refresh(self.window)
        if self.window and self.window.residency:
            self.window.residency.refresh()
        end = start + n
        if not 1 <= n <= (self.tile or 1):
            raise ValueError("invalid token tile")
        if lanes is None:
            if start < 0 or end > kv.shape[2]:
                raise ValueError("invalid KV bounds")
            positions = np.arange(start, end)
        else:
            if any(pos < 0 or pos >= cache.shape[2] for pos, cache in lanes):
                raise ValueError("invalid lane KV bounds")
            positions = np.array([pos for pos, _ in lanes])
        if hidden is None:
            indices = np.asarray(tokens, dtype=np.intp)
            rows = (self.window.embeddings(indices) if self.window is not None else
                    (t[indices] for t in self.tensors("model.embed_tokens")))
            x = decode_rows(*rows, c.bits, self.fp16)
        else:
            x = hidden
        # All layers and both Q/K projections use the same rotary frequencies.
        positions = positions[:, None, None]
        angles = positions * c.theta ** (-np.arange(c.dim // 2) / (c.dim // 2))
        cosine, sine = np.cos(angles).astype("f"), np.sin(angles).astype("f")
        policy = self.adaptive.for_width(n) if self.adaptive else None
        for i in (range(c.layers) if layer is None else (layer,)):
            if policy:
                readers = policy.next_mode()
                begin = time.perf_counter_ns()
            else:
                readers = self.readers
            prefix = f"model.layers.{i}."
            att = prefix + "self_attn."
            h = norm(x, self.w[prefix + "input_layernorm.weight"], c.eps)

            def qk(k):
                u = self.linear(h, att + k + "_proj", readers=readers).reshape(n, -1, c.dim)
                if c.arch == "qwen3":
                    u = norm(u, self.w[att + k + "_norm.weight"], c.eps)
                return rotate(u, cosine, sine)

            q = qk("q").reshape(n, c.kv, c.heads // c.kv, c.dim)
            k = qk("k")
            v = self.linear(h, att + "v_proj", readers=readers).reshape(n, c.kv, c.dim)
            if lanes is None:
                keys, values = kv[i if layer is None else 0]
                keys[start:end], values[start:end] = k, v
            a = np.empty_like(q)
            for r in range(n):
                if lanes is None:
                    prefix_end = start + r + 1
                else:
                    pos, cache = lanes[r]
                    keys, values = cache[i]
                    keys[pos], values[pos] = k[r], v[r]
                    prefix_end = pos + 1
                scores = np.einsum("hgd,thd->hgt", q[r], keys[:prefix_end]) * (c.dim**-0.5)
                prob = np.exp(scores - scores.max(-1, keepdims=True))
                prob /= prob.sum(-1, keepdims=True)
                a[r] = np.einsum("hgt,thd->hgd", prob, values[:prefix_end])
            x = x + self.linear(a.reshape(n, -1), att + "o_proj", readers=readers)
            mlp = prefix + "mlp."
            h = norm(x, self.w[prefix + "post_attention_layernorm.weight"], c.eps)
            gate = self.linear(h, mlp + "gate_proj", readers=readers)
            act = gate * np.exp(-np.logaddexp(0, -gate))
            up = self.linear(h, mlp + "up_proj", readers=readers)
            x = x + self.linear(act * up, mlp + "down_proj", readers=readers)
            if policy:
                policy.record((time.perf_counter_ns() - begin) / 1e6)
        if layer is not None:
            return x
        if predict:
            head = "model.embed_tokens" if c.tied else "lm_head"
            # The vocabulary projection is a different shape. Use the incumbent
            # without charging this potentially large outlier to a layer sample.
            readers = policy.chosen if policy else self.readers
            if greedy_rows:
                if tail is not None:
                    if not 1 <= tail <= n or lanes is not None:
                        raise ValueError("invalid head position range")
                    x = x[-tail:]
                return self.linear(norm(x, self.w["model.norm.weight"], c.eps), head,
                                   top1=True, readers=readers)
            final = x[-1] if lanes is None else x
            logits = self.linear(norm(final, self.w["model.norm.weight"], c.eps), head, readers=readers)
            if not np.isfinite(logits).all():
                raise ArithmeticError("nonfinite logits")
            return logits

    def generate(self, prompt, count):
        ids = self.ids(prompt)
        if count < 1 or len(ids) + count > 1024:
            raise ValueError("use a combined prompt and output length of at most 1024 tokens")
        yield from self.continue_ids(ids, count, self.allocate(len(ids) + count), 0)

    def continue_ids(self, prompt_ids, count, kv, start):
        """Only read KV positions before start. Never modify the supplied prompt."""
        if not 0 <= start < len(prompt_ids) or count < 1:
            raise ValueError("invalid prefix or generation length")
        if self.resources:
            self.resources.refresh(self.window, request=True)
            self.tile = self.resources.tile
        width = getattr(self, "tile", 0) or 1
        self.spec_stats = self.scan_cost = None
        if self.draft is not None and not self.fixed_draft:
            from .speculate import ScanCost

            self.scan_cost = ScanCost()
        for pos in range(start, len(prompt_ids), width):
            self.pricing = self.scan_cost is not None and pos == start
            chunk = prompt_ids[pos:pos + width]
            predict = pos + len(chunk) == len(prompt_ids)
            if predict and self.draft_prefill:
                from .speculate import fuse

                cap = min(self.draft_tokens, count-1, width-len(chunk), (-len(chunk)) % 8)
                if cap:
                    self.lookup_stats = None
                    yield from fuse(self, prompt_ids, count, kv, pos, chunk, cap)
                    return
            if len(chunk) == 1:
                logits = self.step(chunk[0], pos, kv, predict)
            else:
                logits = self._chunk(chunk, pos, kv, predict)
        self.pricing = False
        self.lookup_stats = None
        if self.draft is not None:
            from .speculate import begin_stats, decode

            self.spec_stats = begin_stats()
            self.spec_stats["probes"] = self.scan_cost.stats() if self.scan_cost else None
            yield from decode(self, prompt_ids, count, kv, int(logits.argmax()), self.spec_stats)
            return
        if self.lookup:
            from .lookup import decode

            self.lookup_stats = dict(passes=0, blocks=0, drafted=0, accepted=0, rejected=0, spans=[])
            yield from decode(self, prompt_ids, count, kv, int(logits.argmax()), self.lookup_stats)
            return
        for i in range(count):
            tok = int(logits.argmax())
            if tok in self.spec.eos:
                return
            yield tok
            if i + 1 < count:
                logits = self.step(tok, len(prompt_ids) + i, kv, True)


Qwen = Decoder  # Existing Qwen3 API


def prepare(root, spec=DEFAULT, *, progress=None):
    """Stream to a verified local file. Never replace an existing user file."""
    from .resources import preflight

    preflight(root, spec)
    for name, (size, digest) in spec.files.items():
        dest = local_file(root, name)
        if dest.exists():
            continue  # checked by the loader
        if progress:
            progress(f"Downloading {name} · {size/1e9:.2f} GB")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            h = hashlib.sha256()
            with temp.open("wb") as out:
                if size >= 2 << 30:
                    for offset, chunk in ranges(spec.base + name, size, destination=dest.parent):
                        h.update(chunk)
                        out.write(chunk)
                        if progress and (offset+len(chunk)) % (512 << 20) == 0:
                            progress(f"{name} · {(offset+len(chunk))/size:.0%}")
                else:
                    with urllib.request.urlopen(spec.base + name, timeout=180) as src:
                        remaining = size
                        while remaining:
                            chunk = src.read(min(1 << 20, remaining))
                            if not chunk or len(chunk) > remaining:
                                raise ValueError("short download")
                            remaining -= len(chunk)
                            h.update(chunk)
                            out.write(chunk)
            if h.hexdigest() != digest:
                raise ValueError(f"invalid digest for {name}")
            os.link(temp, dest)
        finally:
            temp.unlink(missing_ok=True)


def session(m, count, prompt=None, *, stats=False, reuse_mib=0):
    import sys

    from .adaptive import PromptReuse
    from .bench import process_usage, timing

    reuse = PromptReuse(m, reuse_mib) if reuse_mib else None
    source = reuse or m
    print(f"{m.spec.name} · CPU · Independent prompts. Enter /quit to exit.")
    if reuse:
        print(f"Local KV reuse for up to {reuse.capacity} positions. Enter /clear to drop the prefix.")
    while True:
        if prompt is None:
            try:
                prompt = input("> ")
            except (EOFError, KeyboardInterrupt):
                print()
                return
        if prompt.strip() == "/quit":
            return
        if reuse and prompt.strip() == "/clear":
            reuse.clear()
            prompt = None
            print("Dropped the saved prefix.")
            continue
        if prompt.strip():
            ids = []
            emitted = 0
            try:
                start = time.perf_counter()
                stamps = []
                for tok in source.generate(prompt, count):
                    if stats:
                        stamps.append(1000 * (time.perf_counter() - start))
                    ids.append(tok)
                    decoded = m.tokenizer.decode(ids)
                    if not decoded.endswith("\ufffd"):
                        print(decoded[emitted:], end="", flush=True)
                        emitted = len(decoded)
                print(m.tokenizer.decode(ids)[emitted:], flush=True)
                if stats:
                    metrics = timing(stamps, 1000 * (time.perf_counter() - start))
                    parts = [f"{len(ids)} tokens"]
                    if stamps:
                        parts.append(f"first token {metrics['first_ms']:.0f} ms")
                    if metrics["decode_tps"] is not None:
                        parts.append(f"{metrics['decode_tps']:.3f} tok/s")
                    peak = process_usage().get("peak_rss_bytes")
                    if peak:
                        parts.append(f"peak RSS {peak / 2**20:.1f} MiB")
                    if reuse:
                        parts.append(f"{reuse.reused} prefix tokens reused")
                    if m.adaptive:
                        widths = m.adaptive.stats()["widths"]
                        choices = ", ".join(f"width {k} → {v['chosen'] or 'standard'}" for k, v in widths.items())
                        parts.append("adaptive readers " + (choices or "standard only"))
                    if m.readers:
                        parts.append(f"up to {m.readers} readers")
                    if m.spec_stats:
                        pre = m.spec_stats.get("prefill", {})
                        accepted = m.spec_stats["accepted"]+pre.get("accepted", 0)
                        drafted = m.spec_stats["drafted"]+pre.get("drafted", 0)
                        parts.append(f"{accepted}/{drafted} draft IDs accepted")
                    if m.window and m.window.residency:
                        parts.append(f"{m.window.residency.used/2**20:.1f} MiB resident")
                    if m.lookup_stats:
                        parts.append(f"{m.lookup_stats['accepted']} lookup tokens accepted")
                    if m.resources:
                        parts.append(f"auto tile {m.tile} · {m.resources.available/2**30:.1f} GiB available")
                    if m.window:
                        parts.append(f"weight window {m.window.capacity / 2**20:g} MiB")
                    print(" · ".join(parts), file=sys.stderr)
            except ValueError as exc:
                print(str(exc))
        prompt = None


def run(args):
    if not args.interactive and not args.prompt:
        raise ValueError("provide a prompt or --interactive")
    if args.tokens > 1024:
        raise ValueError("at most 1024 tokens")
    start = time.perf_counter()
    spec = DEFAULT
    if args.cache:
        prepare(args.cache, spec)
    m = Decoder(args.directory or args.cache, spec, tile=args.tile, window_mib=args.window_mib,
                lookup=args.lookup, readers=args.readers, adaptive=args.adaptive)
    try:
        return _run(args, m, start)
    finally:
        m.close()


def _run(args, m, start):
    spec = m.spec
    if args.interactive:
        return session(m, args.tokens, args.prompt, stats=args.stats)
    loaded = time.perf_counter()
    ids = []
    first = None
    stamps = []
    for token in m.generate(args.prompt, args.tokens):
        stamps.append(1000 * (time.perf_counter() - loaded))
        if first is None:
            first = time.perf_counter() - loaded
        ids.append(token)
    from .bench import process_usage, timing

    metrics = timing(stamps, 1000 * (time.perf_counter() - loaded))
    return dict(
        decode_tps=metrics["decode_tps"],
        p95_gap_ms=metrics["p95_gap_ms"],
        backend=f"native-affine{spec.bits}",
        tile=m.tile,
        readers=m.readers,
        adaptive=m.adaptive.stats() if m.adaptive else None,
        lookup=m.lookup_stats,
        window=m.window.stats() if m.window else None,
        model=spec.name.removesuffix(f"-{spec.bits}bit"),
        text=m.tokenizer.decode(ids),
        generated=ids,
        load_seconds=loaded - start,
        first_token_seconds=first,
        inference_seconds=time.perf_counter() - loaded,
        **process_usage(),
    )
