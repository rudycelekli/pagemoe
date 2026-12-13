"""Greedy, single-user Qwen3-0.6B in about 320 MiB of packed weights."""

import hashlib
import json
import mmap
import os
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

from .core import norm

BASE = "https://huggingface.co/mlx-community/Qwen3-0.6B-4bit/resolve/73e3e38d981303bc594367cd910ea6eb48349da8/"
FILES = {
    "tokenizer.json": (11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    "model.safetensors": (
        335450584,
        "392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2",
    ),
}


def checked(name, root=None):
    n, digest = FILES[name]
    if root is None:
        buf = bytearray(n)
        with urllib.request.urlopen(BASE + name, timeout=180) as response:
            offset = 0
            while offset < n:
                chunk = response.read(min(1 << 20, n - offset))
                if not chunk:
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


def decode_rows(p, s, b):
    q = np.empty((len(p), p.shape[1] * 2), "u1")
    q[:, ::2] = p & 15
    q[:, 1::2] = p >> 4
    return (q.reshape(len(p), -1, 64) * expand(s)[:, :, None] + expand(b)[:, :, None]).reshape(
        len(p), -1
    )


def rotate(x, pos):
    a, b = np.split(x, 2, axis=1)
    t = pos * 1000000.0 ** (-np.arange(64) / 64)
    c, s = np.cos(t).astype("f"), np.sin(t).astype("f")
    return np.concatenate((a * c - b * s, b * c + a * s), axis=1)


class Qwen:
    def __init__(self, root=None):
        from tokenizers import Tokenizer

        from . import _cpu

        self.affine = _cpu.affine
        self.parallel = True
        self.tokenizer = Tokenizer.from_str(bytes(checked("tokenizer.json", root)).decode())
        data = checked("model.safetensors", root)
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
                x = np.frombuffer(view, "<u2").reshape(t["shape"])
                if x.ndim == 1:
                    x = expand(x)
            self.w[key] = x

    def tensors(self, name):
        return tuple(self.w[name + "." + s] for s in ("weight", "scales", "biases"))

    def linear(self, x, name):
        return np.frombuffer(
            self.affine(np.ascontiguousarray(x, "f"), *self.tensors(name), self.parallel), dtype="f"
        )

    def ids(self, prompt):
        if not prompt.strip() or "<|" in prompt:
            raise ValueError("use plain, nonempty text")
        chat = (
            "<|im_start|>user\n"
            + prompt
            + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        return self.tokenizer.encode(chat, add_special_tokens=False).ids

    def step(self, token, pos, kv, predict):
        x = decode_rows(*(t[token : token + 1] for t in self.tensors("model.embed_tokens")))[0]
        for i in range(28):
            prefix = f"model.layers.{i}."
            att = prefix + "self_attn."
            h = norm(x, self.w[prefix + "input_layernorm.weight"], 1e-6)

            def qk(k):
                u = self.linear(h, att + k + "_proj").reshape(-1, 128)
                return rotate(norm(u, self.w[att + k + "_norm.weight"], 1e-6), pos)

            q = qk("q").reshape(8, 2, 128)
            keys, values = kv[i]
            keys[pos] = qk("k")
            values[pos] = self.linear(h, att + "v_proj").reshape(8, 128)
            scores = np.einsum("hgd,thd->hgt", q, keys[: pos + 1]) * (128**-0.5)
            prob = np.exp(scores - scores.max(-1, keepdims=True))
            prob /= prob.sum(-1, keepdims=True)
            a = np.einsum("hgt,thd->hgd", prob, values[: pos + 1])
            x = x + self.linear(a.reshape(-1), att + "o_proj")
            mlp = prefix + "mlp."
            h = norm(x, self.w[prefix + "post_attention_layernorm.weight"], 1e-6)
            gate = self.linear(h, mlp + "gate_proj")
            act = gate * np.exp(-np.logaddexp(0, -gate))
            x = x + self.linear(act * self.linear(h, mlp + "up_proj"), mlp + "down_proj")
        if predict:
            logits = self.linear(norm(x, self.w["model.norm.weight"], 1e-6), "model.embed_tokens")
            if not np.isfinite(logits).all():
                raise ArithmeticError("nonfinite logits")
            return logits

    def generate(self, prompt, count):
        ids = self.ids(prompt)
        if count < 1 or len(ids) + count > 1024:
            raise ValueError("use a combined prompt and output length of at most 1024 tokens")
        kv = np.empty((28, 2, len(ids) + count, 8, 128), "f")
        for pos in range(len(ids) + count - 1):
            logits = self.step(ids[pos], pos, kv, pos >= len(ids) - 1)
            if logits is not None:
                tok = int(logits.argmax())
                if tok in (151643, 151645):
                    break
                yield tok
                ids.append(tok)


def prepare(root):
    """Stream to a verified local file. Never replace an existing user file."""
    root.mkdir(parents=True, exist_ok=True)
    for name, (size, digest) in FILES.items():
        dest = root / name
        if dest.exists():
            continue  # checked by the loader
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as tmp:
            temp = Path(tmp.name)
        try:
            h = hashlib.sha256()
            with urllib.request.urlopen(BASE + name, timeout=180) as src, temp.open("wb") as out:
                remaining = size
                while remaining:
                    chunk = src.read(min(1 << 20, remaining))
                    if not chunk:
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
    print("Qwen3 · CPU · Independent prompts. Enter /quit to exit.")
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
    if args.cache:
        prepare(args.cache)
    m = Qwen(args.directory or args.cache)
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
        backend="native-affine4",
        model="Qwen3-0.6B",
        text=m.tokenizer.decode(ids),
        generated=ids,
        load_seconds=loaded - start,
        first_token_seconds=first,
        inference_seconds=time.perf_counter() - loaded,
    )
