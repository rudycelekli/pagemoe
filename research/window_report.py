"""Offline integrity, coverage, cost and speed checks for the window study."""
from hashlib import sha256
from research.release_assets import historical_digest
import json
from math import ceil, fsum, isfinite
from pathlib import Path
from statistics import median
import sys

from research.window_trial import FILES, REV, EXPERTS, LAYERS, PROMPTS

DIGEST = {"routed": "674139cc84b91279aa6c816a554d456964fe1a8de5f069fa3e57b571bddd9e90", "depth": "3599f4acb810a6f15541fe4452412d6e3f16eee102357fa0c061506e1d7fa342"}
CAP = dict(raw=40, rawLate=40, rawSmall=3, paired=40, progressive=40, serial=3, windowed=3, hybrid=16)
RAW = ("raw", "rawLate", "rawSmall")


def require(condition):
    if not condition:
        raise ValueError("invalid window study")


def valid_hash(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "abcdef0123456789" for c in v)


def validate(data, panel):
    require(data["study"] == panel and data["revision"] == REV and data["sourceBytes"] > 0)
    require(data["code"] == {name: historical_digest(name) for name in FILES})
    routes = data["routes"]
    if panel == "routed":
        require(len(routes) == len(PROMPTS) and all(len(set(r)) == len(r) == 8 for r in routes))
        expected = [(1, e, p) for p, r in zip(PROMPTS, routes) for e in r]
        n = 1
    else:
        require(panel == "depth" and routes == [])
        expected = [(l, e, "synthetic") for l in LAYERS for e in EXPERTS]
        n = 4
    require(len(data["rows"]) == len(expected))
    inputs, weights = {}, {}
    for i, (row, (layer, expert, scenario)) in enumerate(zip(data["rows"], expected)):
        require((row["layer"], row["expert"], row["scenario"]) == (layer, expert, scenario))
        require(0 <= expert < 256 and len(row["trials"]) == 2)
        for field in ("inputs", "outputs"):
            require(len(row[field]) == n and all(valid_hash(v) for v in row[field]))
        require(inputs.setdefault(scenario, row["inputs"]) == row["inputs"])
        require(len(set(row["inputs"])) == n)
        build = row["build"]
        require(build["raw"]["size"] == 35651584 and 512 <= build["compact"]["size"] <= 35660288)
        for name in ("raw", "compact"):
            v = build[name]
            require(valid_hash(v["hash"]) and isfinite(v["install"]) and 0 <= v["convert"] <= v["install"])
            require(weights.setdefault((layer, expert, name), v["hash"]) == v["hash"])
        order = list(CAP)[i % len(CAP):]+list(CAP)[:i % len(CAP)]
        for trial in row["trials"]:
            require(list(trial) == order)
            order.reverse()
            for arm, r in trial.items():
                size = build["raw" if arm in RAW else "compact"]["size"]
                require(len(r["times"]) == n and all(isfinite(t) and t > 0 for t in r["times"]))
                require(0 <= r["setup"] < r["first"] <= r["total"] and isfinite(r["total"]))
                require(r["total"] == r["first"] if n == 1 else r["total"] > r["first"])
                fits = size <= CAP[arm]*1048576 - 786432
                require(r["blocks"] == (1 if fits and arm != "progressive" else 32))
                require(0 <= r["kept"] <= size and r["kept"] <= r["memory"] <= CAP[arm]*1048576)
                require(r["memory"] > 0 and r["memory"] % 65536 == 0)
                require(r["bytes"] == [size]+[size-r["kept"]]*(n-1))
                require((r["kept"] == size) == fits)
                require((r["bytes"], r["memory"]) == (row["trials"][0][arm]["bytes"],
                                                      row["trials"][0][arm]["memory"]))
            require(trial["serial"]["kept"] == trial["windowed"]["kept"])
    return data["rows"]


def summarize(rows):
    totals, cases = {}, []
    for row in rows:
        values = {key: {m: median(t[m][key] for t in row["trials"]) for m in CAP} for key in ("first", "total")}
        best = min(values["first"][m] for m in RAW)
        cases.append(dict(layer=row["layer"], expert=row["expert"], scenario=row["scenario"],
                          ratio=best/values["first"]["windowed"], **values))
    for arm in CAP:
        first = sorted(c["first"][arm] for c in cases)
        source = "raw" if arm in RAW else "compact"
        totals[arm] = dict(first=fsum(first), p95=first[ceil(.95*len(first))-1],
                           total=fsum(c["total"][arm] for c in cases),
                           memory=max(t["trials"][0][arm]["memory"] for t in rows),
                           bytes=sum(sum(t["trials"][0][arm]["bytes"]) for t in rows),
                           install=fsum(t["build"][source]["install"] for t in rows),
                           convert=fsum(t["build"][source]["convert"] for t in rows))
    best = min(RAW, key=lambda a: totals[a]["first"])
    ratios = [c["ratio"] for c in cases]
    return dict(arms=totals, cases=cases, n=len(rows), best=best,
                passed=totals[best]["first"] > totals["windowed"]["first"],
                ratio=totals[best]["first"]/totals["windowed"]["first"],
                wins=sum(v > 1 for v in ratios), median=median(ratios), worst=min(ratios), high=max(ratios))


def report():
    out = {}
    for panel, digest in DIGEST.items():
        payload = Path("results/window-"+panel+".json").read_bytes()
        require(sha256(payload).hexdigest() == digest)
        rows = validate(json.loads(payload), panel)
        out[panel] = summarize(rows)
        if panel == "routed":
            out[panel]["without40"] = summarize([r for r in rows if r["expert"] != 40])["ratio"]
    return out


if __name__ == "__main__":
    text = json.dumps(report(), indent=2, allow_nan=False)+"\n"
    path = Path("docs/window.json")
    if sys.argv[1:] == ["--write"]:
        path.write_text(text)
    else:
        require(text == path.read_text())
