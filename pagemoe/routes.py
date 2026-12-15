"""Optional task-specific selection from a checked local two-order comparison."""
import json
import math
from pathlib import Path
import time

from .device import TTL, identify, save

EXTENDED = ("letter", "rename")
PAIR_TASKS = ("unique", "streak", "clinic", "receipt")
LEDGER_TASKS = ("batches", "balances", "move", "backup")
TASKS = ("revision", "refactor", "code", "writing", *EXTENDED, *PAIR_TASKS, *LEDGER_TASKS)
MODES = ("plain", "device", "paced", "lookup8", "lookup24", "lookup48", "wide")


def choose(rows):
    """Maximize the smaller fractional saving versus plain, including startup."""
    runs = {(r["mode"], r["repeat"]): r for r in rows}
    if len(runs) != len(rows) or len({(r["task"], r["size"]) for r in rows}) != 1:
        raise ValueError("mixed or duplicate measurements")
    reference = runs["plain", 0]["ids"]
    if not reference:
        raise ValueError("empty reference")

    def cost(mode):
        pair = [runs[mode, i] for i in range(2)]
        if not all(r["correct"] and r["eligible"] and r["ids"] == reference for r in pair):
            return None
        times = [r["total_ms"] + 1000*r["load_s"] for r in pair]
        if not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError("invalid measurements")
        return times

    best = dict(mode="plain", margin=0., saved_ms=0.)
    plain = cost("plain")
    if plain:
        for mode in MODES[1:]:
            if (mode, 0) not in runs:
                continue
            candidate = cost(mode)
            if candidate:
                gains = [a-b for a, b in zip(plain, candidate)]
                margin = min(g/t for g, t in zip(gains, plain))
                if margin >= .05 and margin > best["margin"]:
                    best = dict(mode=mode, margin=margin, saved_ms=min(gains))
    return best


def allowed(task, mode):
    if task in LEDGER_TASKS:
        return mode in ("plain","always","ledger")
    if task in PAIR_TASKS:
        return mode in ("plain", "pair")
    return task in TASKS and mode in MODES and (task in EXTENDED or mode not in ("wide", "lookup48"))


def remember(root, binary, size, threads, task, prices, decision):
    if not allowed(task, decision["mode"]):
        raise ValueError("unsupported workload or mode")
    if task in PAIR_TASKS + LEDGER_TASKS:
        prices = []
    elif decision["mode"] != "wide":
        prices = prices[:5]
    key = identify(binary, size, threads)
    record = dict(version=1, device=f"route-{task}-{key}", created=int(time.time()),
                  mode=decision["mode"], margin=decision["margin"], prices_us=prices)
    root.mkdir(parents=True, exist_ok=True, mode=0o700)
    return save(root, record)


def recall(root, binary, size, threads, task):
    if task not in TASKS:
        raise ValueError("unknown workload")
    key = f"route-{task}-{identify(binary, size, threads)}"
    try:
        with (Path(root)/f".pagemoe-{key}.json").open() as f:
            record = json.loads(f.read(4097))
        mode, prices, margin = record["mode"], record["prices_us"], record["margin"]
        if (record["version"] == 1 and record["device"] == key and allowed(task, mode)
                and type(record["created"]) is int and 0 <= time.time()-record["created"] < TTL
                and type(margin) in (float, int) and (margin == 0 if mode == "plain" else .05 <= margin < 1)
                and isinstance(prices, list) and len(prices) == (0 if task in PAIR_TASKS + LEDGER_TASKS else 7 if mode=="wide" else 5)
                and all(type(p) is int and 1 <= p <= 600000000 for p in prices)):
            return record
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        pass
    return None
