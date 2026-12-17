"""Reconcile every shared-bank scan, storage read and result with the frozen routes."""
from collections import Counter
from hashlib import sha256
from research.release_assets import historical_digest
import json
from math import isfinite, fsum
from pathlib import Path
from statistics import median
import sys

from research.fleet_trial import FILES, REV, METHODS, PROMPTS, QUEUE

HASHES = {
    "merge": "95ec39418fa9ffdaa79011e3b2f9a44d6d34df78eed14e83ba1787dd2a4540a9",
    "train": "883e63e776dd2670bbee9e9f8e286848908edbb378635ec8a004763a3dea5d34",
    "repeat": "6aff380681824f9d76ef12ca67aa417307b209f1c691af312d19dfd8f733beb0",
    "seed": "ecd66554e2e0f7bc2157a21aba09d75f162113ba31a8a5799a41cc615146af0c",
}
TEXT = {
    "merge": "Write a Python function to merge two sorted lists without changing either input.",
    "train": "The night train stopped beside a lighthouse. Nobody in the carriage recognized the station.",
    "repeat": "Write a Python function that returns the first repeated character in a string, or None if every character is unique.",
    "seed": "At dawn, the botanist opened a letter from her future self. It contained a map and one small seed.",
}


def require(ok):
    if not ok:
        raise ValueError("invalid shared bank measurement")


def valid_hash(v):
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def splits(method, n):
    if method in ("token", "online"):
        return list(range(1, n+1))
    if method == "queue":
        return [n]
    if method in ("eager", "guided"):
        return [1, n]
    return list(range(4, n, 4))+[n]


def validate(d, name):
    n = len(PROMPTS[name])
    routes = d["routes"]
    require(d["revision"] == REV and d["study"] == name and len(routes) == n)
    require(all(len(set(row)) == len(row) == 8 and all(0 <= i < 256 for i in row) for row in routes))
    require(len(d["nmse"]) == n and all(0 <= v <= 1e-7 for v in d["nmse"]))
    for k in ("inputs", "outputs"):
        require(len(d[k]) == n and all(valid_hash(v) for v in d[k]))
    if name in ("repeat", "seed"):
        require(d["code"] == {k: historical_digest(k) for k in FILES})
    else:
        # Original source fingerprints are bound by the two full artifact hashes.
        require(d["code"] == json.loads(Path("results/fleet-merge.json").read_bytes())["code"])
    require([e["id"] for e in d["experts"]] == sorted(set(sum(routes, []))))
    experts = {e["id"]: e for e in d["experts"]}
    for e in experts.values():
        require(0 < e["size"] <= 35660288+32768 and 2 <= e["blocks"] <= 129)
        require(all(valid_hash(e[k]) for k in ("compact", "rawHash", "scale")))
        require(0 < e["install"] and isfinite(e["install"]))
    methods = {"merge": METHODS, "train": METHODS[2:]+METHODS[:2],
               "repeat": QUEUE, "seed": QUEUE[3:]+QUEUE[:3]}[name]
    require(len(d["trials"]) == 2)
    for trial in d["trials"]:
        require(tuple(trial) == methods)
        methods = methods[::-1]
        for m, record in trial.items():
            require(0 < record["setup"] < record["first"] <= record["total"] and isfinite(record["total"]))
            trace = record["trace"]
            require([t["n"] for t in trace] == splits(m, n))
            require(record["first"] == trace[0]["elapsed"] and record["total"] == trace[-1]["elapsed"])
            s = record["stats"]
            require(s == trace[-1]["stats"] == d["trials"][0][m]["stats"])
            require(all(isinstance(v, int) and v >= 0 for v in s.values()))
            require(s["slots"] == 4 and 2*1048576 < s["memory"] <= 3*1048576)
            require(s["guesses"] >= s["useful"] and s["wasted"] <= s["predictedBytes"])
            if m not in ("predict", "online", "guided"):
                require(s["guesses"] == s["predictedBytes"] == 0)
            start = reads = scans = size = forecasts = correct = 0
            prev = record["setup"]
            for i, t in enumerate(trace):
                end = t["n"]
                require(t["elapsed"] > prev and t["stats"]["memory"] == s["memory"])
                prev = t["elapsed"]
                for expert, count in Counter(sum(routes[start:end], [])).items():
                    passes = (count+3)//4
                    scans += passes
                    reads += passes*experts[expert]["blocks"]
                    size += passes*experts[expert]["size"]
                require(t["stats"]["projections"] == end*8 and t["stats"]["scans"] == scans)
                if t["forecast"] is not None:
                    require(i+1 < len(trace) and t["forecast"] in sum(routes[:end], []))
                    forecasts += 1
                    correct += int(t["forecast"] in sum(routes[end:trace[i+1]["n"]], []))
                start = end
            if m != "guided":
                require((forecasts, correct) == (s["guesses"], s["useful"]))
            require(reads == s["reads"] + s["hits"] - (s["guesses"]-s["useful"]))
            require(size == s["bytes"] + s["saved"] - s["wasted"])


def better(arms, a, b, fields):
    return all(arms[a][key] < arms[b][key] for key in fields)


def summarize(d):
    name = d["study"]
    arms = {}
    for m in d["trials"][0]:
        v = [t[m] for t in d["trials"]]
        arms[m] = dict(v[0]["stats"], first=median(x["first"] for x in v), total=median(x["total"] for x in v))
    if "eager" in arms:
        primary = all(better(arms, "eager", b, ["first", "total", "bytes"]) for b in ("group", "predict"))
        learned = better(arms, "guided", "eager", ["total", "bytes"])
    else:
        primary = better(arms, "predict", "token", ["total", "bytes"])
        learned = better(arms, "predict", "group", ["total", "bytes"])
    return dict(text=TEXT[name], routes=d["routes"], bank=len(d["experts"]), arms=arms,
                disk=sum(e["size"] for e in d["experts"]), install=fsum(e["install"] for e in d["experts"]),
                maxError=max(d["nmse"]), primary=primary, learned=learned)


def report():
    studies, seen = {}, {}
    for name, digest in HASHES.items():
        raw = Path(f"results/fleet-{name}.json").read_bytes()
        require(sha256(raw).hexdigest() == digest)
        d = json.loads(raw)
        validate(d, name)
        for e in d["experts"]:
            signature = (e["rawHash"], e["compact"], e["scale"], e["size"])
            require(seen.setdefault(e["id"], signature) == signature)
        studies[name] = summarize(d)
    return studies


if __name__ == "__main__":
    text = json.dumps(report(), indent=2, allow_nan=False)+"\n"
    path = Path("docs/fleet.json")
    if sys.argv[1:] == ["--write"]:
        path.write_text(text)
    else:
        require(text == path.read_text())
