"""Rebuild the sustained CPU dashboard data from the unabridged public task records."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.bench import timing
from research import repairs
from research.guard_audit import check_guard
from research.sustained import POLICIES, TASKS, quality, verify

PROMPTS = {**TASKS, **{k: repairs.prompt(k) for k in (*repairs.CASES,"visit")}}
ORDER = ("stock5", "adaptive", "ngram", "plain", "stock2", "stock12", "deferred", "splice")
# Each run starts at the first entry. A stopped run can only be a prefix.
DESIGNS = {
    "guard": ("Linux", 2, "4B", repairs.GUARD_ORDER, 2),
    "long": ("Darwin", None, "4B", ("lookup", "guarded", "repair"), 2),
    "repairs": ("Linux", 2, "4B", repairs.ORDER, 2),
    "native": ("Darwin", None, "4B", ("lookup", "repair", "align"), 2),
    "limited": ("Linux", 2, "4B", ORDER, 2),
    "laptop": ("Darwin", 4, "4B", ORDER, 2),
    "replicate": ("Linux", 4, "32B", ("adaptive", "ngram", "lookup48", "guarded"), 1),
    "large": ("Linux", 4, "32B", ("ngram", "adaptive", "stock5"), 1),
}


def audit(r, tokenizer):
    ids, stamps, server = r["ids"], r["token_ms"], r.get("server")
    if not ids:
        raise ValueError("empty reply")
    prompt = MODELS["qwen3"].chat(PROMPTS[r["task"]])
    expected = tokenizer.encode(prompt, add_special_tokens=False).ids
    if r["input_ids"] != expected or (server is not None and (server["prompt_n"] != len(expected)
            or server.get("cache_n", 0) or server["predicted_n"] not in (len(ids), len(ids)+1))):
        raise ValueError("prompt or cache mismatch")
    if not ids or len(ids) > 512 or len(stamps) != len(ids) or tokenizer.decode(ids) != r["output"]:
        raise ValueError("token accounting or detokenization mismatch")
    if (not all(math.isfinite(x) and x >= 0 for x in [*stamps, r["total_ms"], r["load_s"]])
            or r["total_ms"] < stamps[-1] or r["total_ms"] <= 0):
        raise ValueError("invalid elapsed time")
    for k, v in timing(stamps, r["total_ms"]).items():
        if r[k] != v and (v is None or not math.isclose(r[k], v, rel_tol=1e-8)):
            raise ValueError("inconsistent timing")
    if r["task"] in (*repairs.CASES,"visit"):
        length = len(ids) - int(ids[-1] in MODELS["qwen3"].eos)
        valid = dict(eligible=r["stop"] == "eos" and 128 <= length <= 512,
                     content_tokens=length, task_check=r["output"].strip() == repairs.reference(r["task"]))
        if server is None:
            if (r["stop"] == "eos") != (len(ids) < 512):
                raise ValueError("native termination mismatch")
            if r["lookup"]["accepted"] + r["lookup"]["passes"] != len(ids)-int(len(ids) == 512):
                raise ValueError("native verification accounting mismatch")
        elif r["mode"] != "guarded" and bool(r.get("edits")) != (r["mode"] in ("repair", "align")):
            raise ValueError("missing or unexpected edit trace")
        for pos, count, changed in r.get("edits", []):
            if not (3 <= pos <= len(ids) and 0 <= changed <= count <= 48):
                raise ValueError("invalid transfer counts")
            if r["mode"] == "align" and changed:
                raise ValueError("contaminated ablation")
    else:
        valid = quality(r)
    if any(r[k] != v for k, v in valid.items()):
        raise ValueError("stale task check")
    if bool(r["rounds"]) != (r["mode"] in POLICIES):
        raise ValueError("bad controller instrumentation")
    for m, c, a, debt, draft, target in r["rounds"]:
        if min(m, c, a, debt, draft, target) < 0 or a > m+c or m+c > 32:
            raise ValueError("bad draft round")
    if r["mode"] == "guarded":
        r["bound"] = check_guard(r)
    gaps = [v-u for u, v in zip(stamps, stamps[1:])]
    # Expected time until the next token for a uniformly timed glance
    # between first and last arrivals. Long silences dominate this metric.
    r["glance_ms"] = sum(x*x for x in gaps)/(2*sum(gaps)) if gaps else None
    r["max_gap_ms"] = max(gaps, default=None)
    r["digest"] = hashlib.sha256(r["output"].encode()).hexdigest()
    r["trace"] = dict(
        changes=sum(item[2] for item in r.get("edits", [])),
        mixed=sum(m > 0 and c > 0 for m,c,*_ in r["rounds"]),
        lookup=sum(m == 0 and c > 0 for m,c,*_ in r["rounds"]),
        copied_accepted=sum(max(0, a-m) for m,c,a,*_ in r["rounds"]),
        replayed=sum(debt for m,c,a,debt,*_ in r["rounds"] if m),
        eager_positions=sum(m+c+1 for m,c,*_ in r["rounds"]),
    )


def compare(rows, modes, reviews):
    by = {r["mode"]: r for r in rows}
    missing = sorted(set(modes)-by.keys())
    if missing:
        return dict(pass_gate=False, missing=missing)
    repair = "repair" in modes
    controls = [by[k] for k in modes if k not in (*POLICIES, "plain", "repair", "align", "guarded")]
    fastest = min(controls, key=lambda r: r["total_ms"])
    candidate = by["guarded" if repair and "guarded" in modes else "repair" if repair else "adaptive"]
    required = rows if repair or "guarded" in modes else controls+[candidate]+([by["plain"]] if "plain" in by else [])
    exact = all(r["ids"] == candidate["ids"] for r in required)
    screen = all(r["eligible"] and r["task_check"] for r in required)
    review = candidate["task"] not in ("code", "guide") or all(
        reviews.get(r["digest"], {}).get("pass") is True for r in required)
    ratio = fastest["total_ms"]/candidate["total_ms"]
    passed = exact and screen and review and ratio > 1
    ablation = by["align"]["total_ms"]/candidate["total_ms"] if "align" in by else None
    return dict(missing=[], fastest=fastest["mode"], ratio=ratio, exact=exact,
                screen=screen, review=review, pass_gate=passed, alignment_ratio=ablation)


def study(name, host, rows, tokenizer, reviews):
    system, threads, size, modes, repeats = DESIGNS[name]
    edits = "repair" in modes
    candidate = "guarded" if edits and "guarded" in modes else "repair" if edits else "adaptive"
    tasks = list(repairs.CASES) if edits else list(TASKS) if size == "4B" else ["memo"]
    if name == "long":
        tasks = ["visit"]
    if name == "guard":
        tasks = list(repairs.GUARD_TASKS)
    expected = []
    for j, task in enumerate(tasks):
        k = j if name == "native" else 2*j if name in ("repairs", "guard") else 0
        order = modes[k:]+modes[:k]
        for i in range(repeats):
            expected.extend((task, i, mode) for mode in (order if not i else order[::-1]))
    if name in ("repairs", "limited") and (
            host.get("cpus_limit"), host.get("memory_limit"), host.get("swap_limit")) != (2, 6<<30, 0):
        raise ValueError("unverified quota")
    if host["system"] != system or any(r["size"] != size or r["threads"] != threads for r in rows):
        raise ValueError("wrong host, model or thread count")
    if [(r["task"], r["repeat"], r["mode"]) for r in rows] != expected[:len(rows)]:
        raise ValueError("wrong order or duplicate")
    for r in rows:
        if (name in ("native", "long")) != ("server" not in r):
            raise ValueError("wrong backend")
        audit(r, tokenizer)
    results = {}
    for task in tasks:
        cases = [r for r in rows if r["task"] == task]
        rounds = [compare([r for r in cases if r["repeat"] == i], modes, reviews)
                  for i in range(repeats)]
        win = (repeats >= 2 and all(r["pass_gate"] for r in rounds)
               and len({tuple(r["ids"]) for r in cases if r["mode"] == candidate}) == 1)
        results[task] = dict(rounds=rounds, repeatable_win=win,
                             beats_alignment="align" in modes and win and all(r["alignment_ratio"] > 1 for r in rounds))
    return dict(name=name, candidate=candidate, host=host, size=size, threads=threads, planned=len(expected),
                rows=rows, results=results)


def parse(path, name):
    log = path.read_text()
    hosts = re.findall(r"(?:^| )HOST (\{.*\})$", log, re.M)
    if len(hosts) != 1:
        raise ValueError("require one host")
    host = json.loads(hosts[0])
    if name in ("limited", "repairs", "guard"):
        limits = re.search(r" LIMITS \['(\d+)', '(\d+)'\] 6442450944 0", log)
        if not limits:
            raise ValueError("missing container limits")
        quota, period = map(int, limits.groups())
        if not period or quota != 2*period:
            raise ValueError("expected two CPU equivalents")
        host.update(cpus_limit=2, memory_limit=6<<30, swap_limit=0)
    rows = [json.loads(l.split("REPLY ", 1)[1]) for l in log.splitlines()
            if re.match(r"^(?:\S+Z )?REPLY \{", l)]
    return host, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--reviews", type=Path)
    p.add_argument("--recheck", action="store_true")
    for name in DESIGNS:
        p.add_argument("--"+name, type=Path)
    args = p.parse_args()
    verify(args.tokenizer, *MODELS["qwen3"].tokenizer)
    tok = Tokenizer.from_file(str(args.tokenizer))
    if args.recheck:
        data = json.loads(args.output.read_text())
        reviews = data["reviews"]
        sources = {s["name"]: (s["host"], s["rows"]) for s in data["studies"]}
    else:
        reviews = json.loads(args.reviews.read_text()) if args.reviews else {}
        sources = {n: parse(getattr(args, n), n) for n in DESIGNS if getattr(args, n)}
    if not sources:
        p.error("no observations")
    studies = [study(n, host, rows, tok, reviews) for n, (host, rows) in sources.items()]
    doc = dict(prompts=PROMPTS, reviews=reviews, studies=studies)
    if args.recheck:
        if doc != json.loads(args.output.read_text()):
            raise ValueError("stale evidence")
    else:
        args.output.write_text(json.dumps(doc, separators=(",", ":"), allow_nan=False)+"\n")
    for s in studies:
        print(s["name"], len(s["rows"]), s["results"])


if __name__ == "__main__":
    main()
