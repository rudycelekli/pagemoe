"""Regenerate the public compression scorecard from the two independent traces."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from statistics import median, mean
import sys

from pagemoe.__main__ import ergo_traffic
from pagemoe.storage import REV
from research.codec_prompts import FREE, PROMPTS

ERGO = '5a4cf6f6af94df39fb598a2759afb82764bb7caef2cca0545da7561c53a0b782'


def require(condition):
    if not condition:
        raise ValueError("unexpected compression measurement")


def projections(b):
    parts = ergo_traffic()["components"]
    for k in ("attention", "shared_up", "shared_down"):
        parts[k] = parts[k] * (4*b+1) // 64
    for k in ("routed_up", "routed_down"):
        parts[k] = parts[k] * (4*b+1) // 17
    return sum(parts.values())


def scored(t, reference):
    b = t["bits"]
    rows = t["rows"]
    require(len(rows) == 6 and t["bytes"] == 70272 + 2101248*(68 if b == 8 else 8*b+2))
    matches, losses, rates = [], [], []
    for i, (r, ref) in enumerate(zip(rows, reference)):
        ms = r["times"]
        require(r["ids"] == ref["ids"] and r["cached"] == (22 if i else 0))
        require(2 <= len(ms) == len(r["tokens"]) == len(ref["tokens"]) == len(r["nll"]) <= 10)
        require(all(isfinite(x) and x >= 0 for x in r["nll"]))
        require(all(isfinite(b) and b > a for a, b in zip([0]+ms, ms)))
        matches.extend(a == b for a, b in zip(r["tokens"], ref["tokens"]))
        losses.extend(r["nll"])
        rates.append(1000*(len(ms)-1)/(ms[-1]-ms[0]))
    return dict(bytes=t["bytes"], matched=sum(matches), count=len(matches),
                nll=mean(losses), first=median(r["times"][0] for r in rows[1:]),
                rate=median(rates))


def free_scores(t, reference):
    matches, mentions, answers = 0, 0, []
    for (_, pattern), row, ref in zip(FREE, t["rows"], reference):
        require(row["ids"] == ref["ids"] and 1 <= len(row["tokens"]) <= 24)
        matches += row["tokens"] == ref["tokens"]
        mentions += bool(re.search(r"\b("+pattern+r")\b", row["text"], re.I))
        answers.append(row["text"])
    return dict(matches=matches, mentions=mentions, answers=answers)


def summarize(ergo, chrome):
    wasm = sha256(Path("docs/codec.wasm").read_bytes()).hexdigest()
    require(ergo["revision"] == REV and ergo["wasm"] == chrome["wasm"] == wasm)
    require(chrome["engine"] == sha256(Path("docs/codec-model.mjs").read_bytes()).hexdigest())
    tiles = list(ergo["tiles"].values())
    require(len(tiles) == 24)
    study = []
    for i, b in enumerate((2, 3, 4)):
        gains = []
        for tile in tiles:
            t = tile["trials"][i]
            require(t["bits"] == b)
            for arm in ("switch", "pair"):
                require(t[arm]["bytes"]*64 == tile["weights"]*(2+8*b))
                require(isfinite(t[arm]["nmse"]) and t[arm]["nmse"] > 0)
            gains.append(1-t["switch"]["nmse"]/t["pair"]["nmse"])
        study.append(dict(bits=b, wins=sum(g > 0 for g in gains),
                          reduction=median(gains), projected=projections(b)))
    trials = chrome["trials"]
    keys = [(t["bits"], t["mode"]) for t in trials]
    require(sorted(keys) == [(2, 0), (2, 1), (3, 0), (3, 1), (4, 0), (4, 1), (8, 0)])
    require(keys[0] == (8, 0) and chrome["prompts"] == PROMPTS)
    reference = trials[0]["rows"]
    require(len(reference) == 6)
    browser, digests = {}, {}
    for t in trials:
        b, m = t["bits"], t["mode"]
        key = f"{b}-{m}"
        require(re.fullmatch("[a-f0-9]{64}", t["sha256"]))
        digests[key] = t["sha256"]
        browser[key] = scored(t, reference)
    return dict(browser=browser, tiles=study), digests


def followup(free, digests):
    require(free["prompts"] == [p for p, _ in FREE])
    require(free["engine"] == sha256(Path("docs/codec-model.mjs").read_bytes()).hexdigest())
    require(free["wasm"] == sha256(Path("docs/codec.wasm").read_bytes()).hexdigest())
    reference = free["trials"][0]["rows"]
    results = {}
    for t in free["trials"]:
        key = f"{t['bits']}-{t['mode']}"
        require(t["sha256"] == digests[key] and len(t["rows"]) == len(FREE))
        results[key] = free_scores(t, reference)
    require(list(results) == ["8-0", "4-0", "4-1"] and len(free["trials"]) == 3)
    return dict(prompts=free["prompts"], formats=results)


def add_control(results, digests, chrome, control, free, extra):
    # Separate runs on the same prompts. Never substitute a fresh trajectory.
    kernel = sha256(Path("docs/codec-half.wasm").read_bytes()).hexdigest()
    for study, check in ((chrome, control), (free, extra)):
        require(check["wasm"] == kernel and check["engine"] == study["engine"])
        require(check["prompts"] == study["prompts"] and len(check["trials"]) == 2)
        ref, half = check["trials"]
        require(ref["sha256"] == digests["8-0"] and half["bytes"] == results["browser"]["4-1"]["bytes"])
        require(half["bits"] == 4 and half["mode"] == 1)
        require(len(ref["rows"]) == len(half["rows"]) == len(study["prompts"]))
        for r, h, orig in zip(ref["rows"], half["rows"], study["trials"][0]["rows"]):
            require(r["tokens"] == orig["tokens"] and h["ids"] == orig["ids"])
    require(control["trials"][1]["sha256"] == extra["trials"][1]["sha256"])
    t = control["trials"][1]
    digests["4-2"] = t["sha256"]
    results["browser"]["4-2"] = scored(t, chrome["trials"][0]["rows"])
    results["free"]["formats"]["4-2"] = free_scores(extra["trials"][1], free["trials"][0]["rows"])


def render(write=False):
    raw = Path("results/codec-ergo.json").read_bytes()
    require(sha256(raw).hexdigest() == ERGO)
    def read(suffix):
        return json.loads(Path(f"results/codec-{suffix}.json").read_bytes())

    chrome, free = read("browser"), read("free")
    results, digests = summarize(json.loads(raw), chrome)
    results["free"] = followup(free, digests)
    add_control(results, digests, chrome, read("half"), free, read("half-free"))
    for name, content in [
        ("codec.json", json.dumps(results, indent=2)+"\n"),
        ("codec-hashes.mjs", "export const digests = "+json.dumps(digests, indent=2)+";\n"),
    ]:
        path = Path("docs") / name
        if write:
            path.write_text(content)
        else:
            require(path.read_text() == content)


if __name__ == "__main__":
    render(sys.argv[1:] == ["--write"])
