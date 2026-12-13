"""Opt-in range-backed checkpoints. Never pass user text or credentials to the hub."""

import json
import sys
import urllib.request
from collections import OrderedDict

from .storage import REV, Shard, Weights, unique

TINY = "trl-internal-testing/tiny-ErgoForCausalLM"
REVISION = "4d10385596046c3828024ea8a1e79352278f97d5"


class Budget:
    def __init__(self, limit, cache):
        if limit <= 0 or cache < 0:
            raise ValueError("positive payload allowance and nonnegative RAM cache required")
        self.limit = limit
        self.capacity = cache
        self.entries = OrderedDict()
        self.charged = self.hit_bytes = self.used = self.requests = 0

    def reserve(self, n):
        if n <= 0 or self.charged + n > self.limit:
            raise ValueError(
                f"stopped before request of {n:,} bytes, reserved {self.charged:,} of {self.limit:,} bytes"
            )
        self.charged += n
        self.requests += 1

    def read(self, url, start, size):
        from .storage import fetch

        key = (url, start, size)
        if key in self.entries:
            self.entries.move_to_end(key)
            self.hit_bytes += size
            return self.entries[key]
        data = fetch(url, start, size, reserve=self.reserve)
        if size <= self.capacity:
            while self.used + size > self.capacity:
                _, old = self.entries.popitem(last=False)
                self.used -= len(old)
            self.entries[key] = data
            self.used += len(data)
        return data


class StreamingWeights(Weights):
    def __init__(self, tiny, budget):
        self.budget = budget
        self.files = {}
        repo, rev = (TINY, REVISION) if tiny else ("Amazon-FMR/Ergo", REV)
        self.base = f"https://huggingface.co/{repo}/resolve/{rev}/"

        def metadata(filename, limit):
            budget.reserve(limit)
            with urllib.request.urlopen(self.base + filename, timeout=45) as r:
                data = r.read(limit)
                if len(data) == limit:
                    raise ValueError("oversized metadata")
            return json.loads(data, object_pairs_hook=unique)

        self.config = metadata("config.json", 4096)
        self.index = None if tiny else metadata("model.safetensors.index.json", 131072)["weight_map"]

    def open_shard(self, filename):
        return Shard(self.base + filename, remote=True, reader=self.budget.read)


def run(args):
    from .engine import Ergo

    if args.limit_mib < 1 or args.ram_mib < 0:
        raise ValueError("invalid budget")
    budget = Budget(args.limit_mib * 2**20, args.ram_mib * 2**20)
    tiny = args.checkpoint == "tiny"
    if not tiny:
        print(
            "Large Ergo can require ~60 GB of payload per uncached token. Remote ranges disclose access patterns.",
            file=sys.stderr,
        )
    weights = StreamingWeights(tiny, budget)
    model = Ergo(weights, native=args.native)
    if any(t < 0 or t >= model.c["vocab_size"] for t in args.ids):
        raise ValueError("token outside vocabulary")
    generated = []
    for token in model.generate(args.ids, args.tokens):
        generated.append(token)
        print(f"generated ID {token} after {budget.requests} requests", file=sys.stderr)
    return dict(
        backend="native-range",
        checkpoint=args.checkpoint,
        generated=generated,
        requests=budget.requests,
        reserved_bytes=budget.charged,
        cache_hits_bytes=budget.hit_bytes,
        cache_payload_bytes=budget.used,
    )
