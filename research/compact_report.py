"""Pure offline validation and dashboard generation for the compact Wasm trial."""
from hashlib import sha256
from research.release_assets import historical_digest
import json
from math import isfinite, ceil, fsum
from pathlib import Path
from statistics import median
import sys

from pagemoe.storage import REV
from research.compact_trial import DEPTH, FILES, MODES, PROMPTS, FRESH, PAIRED

DIGEST = {
    "depth": "35c8161128ff514d6b7e68d88313a11a906eb08be619ab2e0d52ca1e44460c9d",
    "routed": "6dc7415c322d5eb88132b9530832e1075909c81349461dc63ffe79218711b40a",
    "paired-depth": "1848f1f646dad5ff27c61c4e2817e6f3c89620d0290b98ce2c06c58cd17179c5",
    "paired-fresh": "4dcf412e4fea8d400df875785ee472613c58e6e179b9e5ba099452c19932c2b8",
    "paired-routed": "42d43c9e305e11faa2026c9b76bba3b27d22259b30118e792162d9481ffd5141",
}
RAW = 35651584


def require(test):
    if not test:
        raise ValueError("invalid compact trial")


def digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate(data, name):
    paired = name.startswith("paired-")
    study = name.split("-")[-1]
    depth = study != "routed"
    modes = PAIRED if paired else MODES
    target = "paired" if paired else "compact"
    require(data.get("study") == (study if paired else None))
    require(data["revision"] == REV and data["depth"] is depth)
    if paired:
        require(set(data["code"]) == set(FILES))
        for file in FILES:
            require(historical_digest(file) == data["code"][file])
    else:
        # The full artifact digest pins the original sources at 04edb34.
        require(data["code"] == json.loads(Path("results/compact-routed.json").read_bytes())["code"])
    if depth:
        require(data["routes"] == [])
        layers, experts = (FRESH, (63, 204)) if study == "fresh" else (DEPTH, (11, 173))
        expected = {(l, e, "synthetic") for l in layers for e in experts}
    else:
        routes = data["routes"]
        require(len(routes) == len(PROMPTS) and all(len(row) == len(set(row)) == 8 for row in routes))
        expected = {(1, e, k) for k, row in zip(PROMPTS, routes) for e in row}
    seen = set()
    calls = []
    for row in data["rows"]:
        layer, expert, build = row["layer"], row["expert"], row["build"]
        require((layer, expert) not in seen and 0 <= expert < 256 and row["trials"])
        seen.add((layer, expert))
        require(set(build) == set(modes) and digest(row["hash"]))
        require(build["raw"]["bytes"] == RAW and build["raw"]["removed"] == build["raw"]["sparse"] == 0)
        info = build["compact"]
        require(0 <= info["removed"] <= 4096 and 0 <= info["sparse"] <= 4096-info["removed"])
        require(512 <= info["bytes"] <= RAW+8704)
        if paired:
            for m in modes:
                base = build["raw" if m.startswith("raw") else "compact"]
                require(all(build[m][k] == base[k] for k in ("bytes", "removed", "sparse", "memory")))
        else:
            require(build["column"]["bytes"] == RAW+8704)
            require(info["removed"] == build["prune"]["removed"])
            require(info["bytes"] <= build["prune"]["bytes"] <= RAW+8704)
        for m in modes:
            require(build[m]["bytes"] <= build[m]["memory"] and isfinite(build[m]["ms"])
                    and build[m]["ms"] >= 0)
        for i, probe in enumerate(row["trials"]):
            name, r = probe["scenario"], probe["result"]
            key = layer, expert, name
            require(key in expected and set(r) == set(modes))
            expected.remove(key)
            require(0 <= probe["nmse"] <= 1e-7 and digest(probe["output"]))
            require(0 <= r["compact"]["active"] <= r["raw"]["active"] <= 4096)
            if paired:
                for m in modes:
                    base = r["raw" if m.startswith("raw") else "compact"]
                    require(all(r[m][k] == base[k] for k in ("read", "active")))
            else:
                require(r["raw"]["active"] == r["column"]["active"])
                require(r["compact"]["active"] == r["prune"]["active"])
            for m in modes:
                require(len(r[m]["ms"]) == len(modes) and 0 < r[m]["read"] <= build[m]["bytes"])
                require(all(isfinite(v) and v > 0 for v in [r[m]["first"], *r[m]["ms"]]))
            warm = {m: median(r[m]["ms"]) for m in modes}
            calls.append(dict(layer=layer, expert=expert, scenario=name, removed=info["removed"],
                              warm=warm, ratio=warm["raw"]/warm[target],
                              size=info["bytes"], read={k: v["read"] for k, v in r.items()},
                              first={m: build[m]["ms"]+r[m]["first"] for m in modes} if i == 0 else {}))
    require(not expected)
    return calls


def summary(calls, modes, target):
    ratios = sorted(c["ratio"] for c in calls)
    unique = [c for c in calls if c["first"]]
    warm = {m: fsum(c["warm"][m] for c in calls) for m in modes}
    return dict(n=len(calls), unique=len(unique), wins=sum(r > 1 for r in ratios),
                median=median(ratios), low=min(ratios), high=max(ratios),
                warm=warm, ratio=warm["raw"]/warm[target],
                p95={m: sorted(c["warm"][m] for c in calls)[ceil(.95*len(calls))-1] for m in modes},
                first={m: fsum(c["first"][m] for c in unique) for m in modes},
                bytes=sum(c["size"] for c in unique), raw=RAW*len(unique),
                read={m: sum(c["read"][m] for c in calls) for m in modes},
                removed=sum(c["removed"] for c in unique), neurons=len(unique)*4096)


def comparisons(calls):
    times = summary(calls, PAIRED, "paired")["warm"]
    return {m: dict(ratio=times[m]/times["paired"],
                    wins=sum(c["warm"][m] > c["warm"]["paired"] for c in calls))
            for m in PAIRED if m != "paired"}


def faster(controls):
    return all(controls[k]["ratio"] > 1 for k in ("raw", "rawLate", "compact"))


def report():
    out = {}
    for name, digest in DIGEST.items():
        paired = name.startswith("paired-")
        study = name.split("-")[-1]
        depth = study != "routed"
        data = Path("results/"+(name if paired else "compact-"+name)+".json").read_bytes()
        require(sha256(data).hexdigest() == digest)
        calls = validate(json.loads(data), name)
        groups = FRESH if study == "fresh" else DEPTH if depth else PROMPTS
        field = "layer" if depth else "scenario"

        def summarize(items):
            return summary(items, PAIRED, "paired") if paired else summary(items, MODES, "compact")

        out[name] = dict(total=summarize(calls),
                         groups={g: summarize([c for c in calls if c[field] == g]) for g in groups},
                         calls=calls)
        if paired:
            out[name]["controls"] = comparisons(calls)
            if study == "fresh":
                out[name]["passed"] = faster(out[name]["controls"])
        if study != "fresh":
            out[name]["sensitivity"] = summarize([c for c in calls if (c["layer"] != 2 if depth else
                                                  c["expert"] not in (40, 191, 34))])
        if paired and study != "fresh":
            def identities(key):
                j = json.loads(Path("results/"+key+".json").read_bytes())
                return {(r["layer"], r["expert"], p["scenario"]): (r["hash"], p["output"])
                        for r in j["rows"] for p in r["trials"]}
            before, after = identities("compact-"+study), identities(name)
            require(before.keys() == after.keys() and all(before[k][0] == after[k][0] for k in before))
            matches = sum(before[k][1] == after[k][1] for k in before)
            out[name]["crossRunReferenceMatches"] = matches
            # Fixed synthetic probes repeat exactly. Routed inputs are recomputed
            # by the prefix on each CPU and were not logged in either protocol.
            if depth:
                require(matches == len(before))
    return out


if __name__ == "__main__":
    text = json.dumps(report(), indent=2, allow_nan=False)+"\n"
    target = Path("docs/compact.json")
    if sys.argv[1:] == ["--write"]:
        target.write_text(text)
    else:
        require(text == target.read_text())
