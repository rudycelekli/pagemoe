"""Optional public first-block experiment. No user prompts or generated traces sent upstream."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .core import attend, norm, relu2, residual, route
from .storage import amazon

IDS = [2, 251350, 33172, 18729, 519, 1752, 2165, 11708, 251334, 7503, 251434, 108, 1120, 5502, 593]


def prefix():
    # This experiment reads complete matrices in memory, and retains just the hidden rows.
    emb, dense, sparse = [amazon(i) for i in (1, 2, 3)]
    x = np.stack([emb.get("tok_embeddings.weight", i) for i in IDS])

    def project(shard, name, x):
        rows = shard.info[name]["shape"][0]

        def tile(i):
            return x @ shard.get(name, i, min(2048, rows - i)).T

        with ThreadPoolExecutor(max_workers=3) as pool:
            return np.concatenate(list(pool.map(tile, range(0, rows, 2048))), axis=1)

    for i, shard in enumerate([dense, sparse]):
        layer = f"layers.{i}."

        def get(key):
            return shard.get(layer + key)

        h = norm(x, get("attention_norm.weight"))
        qkv = project(shard, layer + "attention.wqkv.weight", h)
        a, _ = attend(
            qkv, get("attention.q_norm.weight"), get("attention.k_norm.weight"), 64, 8, 1e-12, 512, 1e6
        )
        branch = project(shard, layer + "attention.wo.weight", a)
        x = residual(
            x, norm(branch, get("post_attention_norm.weight")), get("post_attention_residual.scale")
        )
        h = norm(x, get("ffn_norm.weight"))
        if i == 0:
            u = project(shard, layer + "feed_forward.up.weight", h)
            branch = project(shard, layer + "feed_forward.down.weight", relu2(u))
            x = residual(x, norm(branch, get("post_ffn_norm.weight")), get("post_ffn_residual.scale"))
    ids, _ = route(h, get("feed_forward.gate_kernel"), get("feed_forward.router_bias"), 8, np.sqrt(8))
    return h, ids, sum(s.bytes for s in (emb, dense, sparse))
