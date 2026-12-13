"""Greedy, packed CPU inference for pinned Qwen and Llama-family models."""

import hashlib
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

DEFAULT = MODELS["qwen3"]
BASE, FILES = DEFAULT.base, DEFAULT.files


def checked(name, root=None, spec=DEFAULT):
    n, digest = spec.files[name]
    if root is None:
        buf = bytearray(n)
        with urllib.request.urlopen(spec.base + name, timeout=180) as response:
            offset = 0
            while offset < n:
                chunk = response.read(min(1 << 20, n - offset))
                if not chunk or len(chunk) > n - offset:
                    raise ValueError("short weight download")
                buf[offset : offset + len(chunk)] = chunk
                offset += len(chunk)
    else:
        with (Path(root) / name).open("rb") as f:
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
    def __init__(self, root=None, spec=DEFAULT, *, tile=8):
        from tokenizers import Tokenizer

        from . import _cpu

        if type(tile) is not int or not 0 <= tile <= 8:
            raise ValueError("use a prompt tile size from 1 to 8, or 0 for the original kernel")
        self.tile = tile
        self.spec = spec
        self.fp16 = spec.arch != "qwen3"
        self.affine = _cpu.affine
        self.parallel = True
        self.tokenizer = Tokenizer.from_str(bytes(checked("tokenizer.json", root, spec)).decode())
        data = checked("model.safetensors", root, spec)
        base = int.from_bytes(data[:8], "little") + 8
        self.w = {}
        for key, t in json.loads(data[8:base]).items():
            if key == "__metadata__":
                continue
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

    def linear(self, x, name):
        rows = len(x) if x.ndim == 2 else 1
        if not 1 <= rows <= (self.tile or 1):
            raise ValueError("input exceeds the configured tile size")
        data = self.affine(
            np.ascontiguousarray(x, "f"), *self.tensors(name),
            self.parallel, self.spec.bits, self.fp16, rows if self.tile else 0,
        )
        y = np.frombuffer(data, dtype="f")
        if x.ndim == 2:
            y = y.reshape(rows, -1)
        bias = self.w.get(name + ".bias")
        return y if bias is None else y + bias

    def ids(self, prompt):
        return self.tokenizer.encode(self.spec.chat(prompt), add_special_tokens=False).ids

    def allocate(self, length):
        c = self.spec
        return np.empty((c.layers, 2, length, c.kv, c.dim), "f")

    def step(self, token, pos, kv, predict):
        return self._chunk([token], pos, kv, predict)

    def _chunk(self, tokens, start, kv, predict):
        """Run one layer at a time across consecutive positions of a single prompt."""
        c = self.spec
        n = len(tokens)
        end = start + n
        if not 1 <= n <= (self.tile or 1) or start < 0 or end > kv.shape[2]:
            raise ValueError("invalid token tile or KV bounds")
        indices = np.asarray(tokens, dtype=np.intp)
        rows = (t[indices] for t in self.tensors("model.embed_tokens"))
        x = decode_rows(*rows, c.bits, self.fp16)
        # All layers and both Q/K projections use the same rotary frequencies.
        positions = np.arange(start, end)[:, None, None]
        angles = positions * c.theta ** (-np.arange(c.dim // 2) / (c.dim // 2))
        cosine, sine = np.cos(angles).astype("f"), np.sin(angles).astype("f")
        for i in range(c.layers):
            prefix = f"model.layers.{i}."
            att = prefix + "self_attn."
            h = norm(x, self.w[prefix + "input_layernorm.weight"], c.eps)

            def qk(k):
                u = self.linear(h, att + k + "_proj").reshape(n, -1, c.dim)
                if c.arch == "qwen3":
                    u = norm(u, self.w[att + k + "_norm.weight"], c.eps)
                return rotate(u, cosine, sine)

            q = qk("q").reshape(n, c.kv, c.heads // c.kv, c.dim)
            keys, values = kv[i]
            keys[start:end] = qk("k")
            values[start:end] = self.linear(h, att + "v_proj").reshape(n, c.kv, c.dim)
            a = np.empty_like(q)
            for r in range(n):
                # Projections for future positions are ready but must stay invisible.
                prefix_end = start + r + 1
                scores = np.einsum("hgd,thd->hgt", q[r], keys[:prefix_end]) * (c.dim**-0.5)
                prob = np.exp(scores - scores.max(-1, keepdims=True))
                prob /= prob.sum(-1, keepdims=True)
                a[r] = np.einsum("hgt,thd->hgd", prob, values[:prefix_end])
            x = x + self.linear(a.reshape(n, -1), att + "o_proj")
            mlp = prefix + "mlp."
            h = norm(x, self.w[prefix + "post_attention_layernorm.weight"], c.eps)
            gate = self.linear(h, mlp + "gate_proj")
            act = gate * np.exp(-np.logaddexp(0, -gate))
            x = x + self.linear(act * self.linear(h, mlp + "up_proj"), mlp + "down_proj")
        if predict:
            head = "model.embed_tokens" if c.tied else "lm_head"
            logits = self.linear(norm(x[-1], self.w["model.norm.weight"], c.eps), head)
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
        width = getattr(self, "tile", 0) or 1
        for pos in range(start, len(prompt_ids), width):
            chunk = prompt_ids[pos:pos + width]
            predict = pos + len(chunk) == len(prompt_ids)
            if len(chunk) == 1:
                logits = self.step(chunk[0], pos, kv, predict)
            else:
                logits = self._chunk(chunk, pos, kv, predict)
        for i in range(count):
            tok = int(logits.argmax())
            if tok in self.spec.eos:
                return
            yield tok
            if i + 1 < count:
                logits = self.step(tok, len(prompt_ids) + i, kv, True)


Qwen = Decoder  # Existing Qwen3 API


def prepare(root, spec=DEFAULT):
    """Stream to a verified local file. Never replace an existing user file."""
    root.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in spec.files.items():
        dest = root / name
        if dest.exists():
            continue  # checked by the loader
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(spec.base + name, timeout=180) as src, temp.open("wb") as out:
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


def session(m, count, prompt=None):
    print(f"{m.spec.name} · CPU · Independent prompts. Enter /quit to exit.")
    while True:
        if prompt is None:
            try:
                prompt = input("> ")
            except (EOFError, KeyboardInterrupt):
                print()
                return
        if prompt.strip() == "/quit":
            return
        if prompt.strip():
            ids = []
            emitted = 0
            try:
                for tok in m.generate(prompt, count):
                    ids.append(tok)
                    decoded = m.tokenizer.decode(ids)
                    if not decoded.endswith("\ufffd"):
                        print(decoded[emitted:], end="", flush=True)
                        emitted = len(decoded)
                print(m.tokenizer.decode(ids)[emitted:])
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
    m = Decoder(args.directory or args.cache, spec, tile=args.tile)
    if args.interactive:
        return session(m, args.tokens, args.prompt)
    loaded = time.perf_counter()
    ids = []
    first = None
    stamps = []
    for token in m.generate(args.prompt, args.tokens):
        stamps.append(1000 * (time.perf_counter() - loaded))
        if first is None:
            first = time.perf_counter() - loaded
        ids.append(token)
    from .bench import timing

    metrics = timing(stamps, 1000 * (time.perf_counter() - loaded))
    return dict(
        decode_tps=metrics["decode_tps"],
        p95_gap_ms=metrics["p95_gap_ms"],
        backend=f"native-affine{spec.bits}",
        tile=m.tile,
        model=spec.name.removesuffix(f"-{spec.bits}bit"),
        text=m.tokenizer.decode(ids),
        generated=ids,
        load_seconds=loaded - start,
        first_token_seconds=first,
        inference_seconds=time.perf_counter() - loaded,
    )
