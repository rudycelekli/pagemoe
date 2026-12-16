"""Regenerate the browser study from the two pinned, measurements-only artifacts."""
from hashlib import sha256
import json
import math
from pathlib import Path
import statistics
import sys

from pagemoe.storage import REV
from pagemoe.suite import CASES
from research.expert_trial import TRAIN, TEST, CALIBRATION

FROZEN = "226d19fb55c1c671ba7cf7119c56bfb89746cd14de05e68be87dabda72c6e310"
FOLLOWUP = "640f65f0916d024a072564a733818f9ce327ed4fc5bd5625fd8441f13e28549c"
BANK = "fe598af3a494511ce3aa6872b0498bd49f66f091fafd6aa682369389328ebf5a"
ARMS = ("fixed", "protect_up", "protect_down", "rotated", "adaptive")
RAW = 128*8192*34
PACKED = 128*(8192*26+1)


def check(valid):
    if not valid:
        raise ValueError("invalid expert study")


def load(file, digest):
    raw = Path(file).read_bytes()
    check(sha256(raw).hexdigest() == digest)
    data = json.loads(raw)
    check(data["revision"] == REV and data["training"] == list(TRAIN))
    for name, expected in data["code"].items():
        check(sha256(Path(name).read_bytes()).hexdigest() == expected)
    return data


def valid_error(v):
    return math.isfinite(v["nmse"]) and v["nmse"] >= 0 and abs(v["cosine"]) <= 1.0000001


def study(data):
    check(data["calibration"] == list(CALIBRATION))
    check(data["calibrationRows"] == sum(len(CASES[k]) for k in CALIBRATION))
    suite = json.loads(Path("docs/suite.json").read_bytes())
    experts = data["experts"]
    keys = {(r["prompt"], str(r["expert"])) for r in suite["rows"] if r["prompt"] in TEST}
    check(not set(map(int, experts)).intersection(TRAIN))
    rows = []
    for k, e in experts.items():
        alloc = e["allocation"]
        check(all(v > 0 and a in {f"{i}/{j}" for i in (2, 3, 4) for j in (2, 3, 4)}
                  for a, v in alloc.items()))
        check(sum(alloc.values()) == 128 and sum(sum(map(int, a.split("/")))*v
                                                 for a, v in alloc.items()) == 768)
        check(e["rawBytes"] == RAW and 0 < e["exactBytes"] <= RAW+128*16)
        for row in e["results"]:
            check((row["scenario"], k) in keys)
            keys.remove((row["scenario"], k))
            check(row["cpu"]["nmse"] <= 1e-7 and valid_error(row["cpu"]))
            check(set(row["arms"]) == set(ARMS))
            check(all(valid_error(r) and r["bytes"] == PACKED for r in row["arms"].values()))
            rows.append(row)
    check(not keys and len(rows) == 24 and len(experts) == 23)
    routed = data["routed"]
    check(set(routed) == set(TEST))
    for v in routed.values():
        check(set(v) == set(ARMS) and all(map(valid_error, v.values())))
    count = len(experts)
    # Charge the same 128-entry page-end directory for every variable-length format.
    totals = {k: sum(e[k] for e in experts.values())+512*count
              for k in ("exactBytes", "localBytes", "zstdBytes")}
    totals["exactBytes"] += 2048
    totals["localBytes"] += 2048*count
    totals.update(rawBytes=count*RAW, lossyBytes=count*PACKED+160)
    return dict(totals=totals, routed=routed,
                rawMs=statistics.median(r["rawMs"] for r in rows),
                exactMs=statistics.median(r["exactMs"] for r in rows),
                individualWins=sum(r["arms"]["adaptive"]["nmse"] < r["arms"]["fixed"]["nmse"]
                                   for r in rows),
                wins=sum(v["adaptive"]["nmse"] < min(v[k]["nmse"] for k in ARMS[:3])
                         for v in routed.values()))


def selective(d, bank=False):
    experts = d["experts"]
    length = 0
    for i, k in enumerate(TEST):
        length += len(CASES[k]) - (2 if bank else 1)
        check(d["positions"][i] == length-1)
    check(len(d["routes"]) == len(TEST))
    keys = {(k, str(e)) for k, route in zip(TEST, d["routes"]) for e in route}
    check(len(keys) == 24 and all(len(route) == 8 for route in d["routes"]))
    summary = {}
    for k in TEST:
        rows = []
        for e, trial in experts.items():
            check(trial["rawBytes"] == RAW and 0 < trial["stored"] <= RAW+512+128*(116 if bank else 76))
            for r in trial["results"]:
                if r["scenario"] != k:
                    continue
                check((k, e) in keys)
                keys.remove((k, e))
                check(0 <= r["nmse"] <= 1e-7 and 0 < r["read"] <= trial["stored"])
                check(0 < r["zstdRead"] <= trial["indexedZstd"])
                check(0 <= r["pairs"] <= 2048 and r["pairs"] <= r["active"] <= r["pairs"]*2)
                check((128*17+r["pairs"])*8192 <= r["rawRead"] <= RAW)
                rows.append(r)
        summary[k] = dict(raw=8*RAW, rawRead=sum(r["rawRead"] for r in rows),
                          read=34*512+sum(r["read"] for r in rows),
                          zstdRead=sum(r["zstdRead"] for r in rows),
                          active=sum(r["active"] for r in rows))
    check(not keys and sum(len(e["results"]) for e in experts.values()) == 24)
    rows = [v for e in experts.values() for v in e["results"]]
    return dict(cases=summary, unique=len(experts), overlap=sorted(set(TRAIN).intersection(map(int, experts))),
                raw=len(experts)*RAW, stored=34*512+sum(e["stored"] for e in experts.values()),
                zstd=sum(e["indexedZstd"] for e in experts.values()),
                rawMs=statistics.median(r["rawMs"] for r in rows),
                ms=statistics.median(r["ms"] for r in rows))


def render(write=False):
    data = study(load("results/expert-browser.json", FROZEN))
    data["selective"] = selective(load("results/expert-select.json", FOLLOWUP))
    data["bank"] = selective(load("results/expert-bank.json", BANK), bank=True)
    text = json.dumps(data, indent=2, allow_nan=False)+"\n"
    target = Path("docs/expert.json")
    if write:
        target.write_text(text)
    else:
        check(text == target.read_text())


if __name__ == "__main__":
    render(sys.argv[1:] == ["--write"])
