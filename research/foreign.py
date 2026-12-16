"""Read pinned, real Kimi K2 layer-1 experts and aligned contextual states.
No model repository Python is executed. FP8 weights are decoded into FP32.
"""

import ast
import base64
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import math
from urllib.request import urlopen

import numpy as np

from pagemoe.core import norm
from pagemoe.storage import Shard, TYPES

KIMI = "fd1984e2b7a3350dbf7305fe73a4ede25c14de50"
BASE = f"https://huggingface.co/moonshotai/Kimi-K2-Instruct/resolve/{KIMI}/"


def tokenizer():
    import tiktoken

    def pinned(name, digest):
        with urlopen(BASE + name, timeout=90) as f:
            data = f.read(4 << 20)
        if sha256(data).hexdigest() != digest:
            raise ValueError("unexpected tokenizer artifact")
        return data

    # Extract just the literal list of regex strings from the pinned source.
    code = pinned(
        "tokenization_kimi.py", "b52cbff687ee5b32c8c0551da9974c678d39be0f3c890d53727888557b850c1f"
    )
    (patterns,) = [
        ast.literal_eval(n.value.args[0])
        for n in ast.walk(ast.parse(code))
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "pat_str"
    ]
    raw = pinned("tiktoken.model", "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103")
    ranks = {base64.b64decode(k): int(v) for k, v in (row.split() for row in raw.splitlines() if row)}
    return tiktoken.Encoding(
        name="k2", pat_str="|".join(patterns), mergeable_ranks=ranks, special_tokens={}
    )


def embeddings(shard, name, prompts):
    """Coalesce requested rows up to a 16 MiB window without storing the vocabulary."""
    ids = sorted(set(sum(prompts, [])))
    size = shard.info[name]["shape"][1] * 2
    spans = []
    for i in ids:
        if not spans or (i - spans[-1][0] + 1) * size > 16 << 20:
            spans.append([])
        spans[-1].append(i)

    def load(group):
        lo = group[0]
        rows = shard.get(name, lo, group[-1] + 1 - lo).reshape(-1, size // 2)
        return {i: rows[i - lo].copy() for i in group}

    result = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for rows in pool.map(load, spans):
            result.update(rows)
    return result


def e4m3():
    x = np.arange(256)
    m = x & 7
    e = (x >> 3) & 15
    y = np.where(e, (1 + m / 8) * np.exp2(e - 7), m / 512)
    y[(x & 127) == 127] = np.nan
    return np.where(x >= 128, -y, y).astype("f")


class KimiShard(Shard):
    types = {**TYPES, "F8_E4M3": "u1"}

    def __init__(self, layer):
        super().__init__(BASE + f"model-{layer + 1}-of-61.safetensors", remote=True)
        self.layer = layer

    def weight(self, name):
        key = f"model.layers.{self.layer}." + name
        if self.info[key]["dtype"] != "F8_E4M3":
            return self.get(key)
        raw = self.get(key)
        scales = self.get(key + "_scale_inv")
        n, d = raw.shape
        if d % 128 or scales.shape != ((n + 127) // 128, d // 128):
            raise ValueError("FP8 scale shape mismatch")
        lut = e4m3()
        w = np.empty(raw.shape, "f")
        for i in range(0, n, 128):
            values = lut[raw[i : i + 128]]
            values.reshape(len(values), -1, 128)[:] *= scales[i // 128, :, None]
            if not np.isfinite(values).all():
                raise ValueError("invalid FP8 tensor")
            w[i : i + 128] = values
        return w


def rope(x):
    # K2 uses interleaved rotary pairs and YaRN at the checkpoint settings.
    def boundary(rotations):
        return 32 * math.log(4096 / (2 * math.pi * rotations)) / math.log(50000)

    lo, hi = math.floor(boundary(32)), math.ceil(boundary(1))
    i = np.arange(32)
    ramp = np.clip((i - lo) / (hi - lo), 0, 1)
    theta = np.outer(np.arange(len(x)), 50000.0 ** (-i / 32) * (1 - ramp + ramp / 32))
    c, s = np.cos(theta)[:, None].astype("f"), np.sin(theta)[:, None].astype("f")
    a, b = x[..., ::2], x[..., 1::2]
    return np.concatenate([a * c - b * s, b * c + a * s], axis=-1)


def attention(q, k, rot, v):
    query = np.concatenate([q[:, :, :128], rope(q[:, :, 128:])], axis=-1)
    key = np.concatenate([k, np.broadcast_to(rope(rot), (len(k), 64, 64))], axis=-1)
    scores = np.einsum("thd,shd->hts", query, key)
    scores *= (1 + 0.1 * math.log(32)) ** 2 / math.sqrt(192)
    scores[:, np.triu(np.ones((len(q), len(q)), bool), 1)] = -np.inf
    probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
    probs /= probs.sum(axis=-1, keepdims=True)
    return np.einsum("hts,shd->thd", probs, v).reshape(len(q), -1)


def silu(v):
    return v * np.exp(-np.logaddexp(0, -v))


def prefix(prompts):
    first, second = KimiShard(0), KimiShard(1)
    table = embeddings(first, "model.embed_tokens.weight", prompts)
    x = np.stack([table[i] for prompt in prompts for i in prompt])
    del table
    cuts = np.cumsum([len(p) for p in prompts])[:-1]
    for layer in (first, second):

        def normalize(v, name):
            return norm(v, layer.weight(name + ".weight"), 1e-6)

        def project(v, name):
            return v @ layer.weight(name + ".weight").T

        h = normalize(x, "input_layernorm")
        a = "self_attn."
        q = project(normalize(project(h, a + "q_a_proj"), a + "q_a_layernorm"), a + "q_b_proj")
        kv = project(h, a + "kv_a_proj_with_mqa")
        pair = project(normalize(kv[:, :512], a + "kv_a_layernorm"), a + "kv_b_proj").reshape(
            -1, 64, 256
        )
        chunks = [
            np.split(v, cuts)
            for v in (q.reshape(-1, 64, 192), pair[:, :, :128], kv[:, None, 512:], pair[:, :, 128:])
        ]
        out = np.concatenate([attention(*part) for part in zip(*chunks)])
        x = x + project(out, a + "o_proj")
        del q, kv, pair, chunks, out
        h = normalize(x, "post_attention_layernorm")
        if layer is first:
            mid = silu(project(h, "mlp.gate_proj")) * project(h, "mlp.up_proj")
            x = x + project(mid, "mlp.down_proj")
            del mid
    if not np.isfinite(h).all():
        raise ValueError("nonfinite Kimi hidden state")
    return h, second, first.bytes + second.bytes
