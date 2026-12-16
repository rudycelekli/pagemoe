"""Recompute public report from checked-in, digest-pinned trial records."""

from collections import Counter
from hashlib import sha256
import json
from math import comb, isfinite
from pathlib import Path
import re
from statistics import median

from pagemoe.storage import REV
from research.online_trial import PANEL, TOKENIZER
from research.bridge_trial import NEWS, RANK, N
from research.foreign import KIMI

DIGESTS = {
    "online-code": "2cb6efc0192d0bf073489023123a785c4ab22cd5f674bdbce8948d85805a16c3",
    "online-french": "76f75770d0320038e031c84515559caa47d74064ea3987e293d9a2ec460f2be4",
    "online-deep": "cc08e3edfd3f541cecdd020c8411b9336ef92c0728f38eb2555ea7aae896f553",
    "hybrid-bridge": "e0861e65952ea7146542770cd76f13fa027c7b1a279043230aa23ab369d12a31",
    "bank-portable": "b39b1a41b08a9bae9e500e15ee5e599604f0c9b615580a6c2df19718c05eb05f",
    "calls-margin": "c55473998e5f811959f65cb75de1027e1afacf4c751d2702b4732fce4e800659",
}
ROOT = Path(__file__).resolve().parents[1]
ARMS = {"host", "nativeKimi", "ergo", "kimi", "equal"}


def require(condition):
    if not condition:
        raise ValueError("invalid trial record")


def digest(s):
    return bool(re.fullmatch("[0-9a-f]{64}", s))


def read(key):
    data = (ROOT / "results" / f"{key}.json").read_bytes()
    require(sha256(data).hexdigest() == DIGESTS[key])
    return json.loads(data)


def pair(a, b, y):
    wins = sum(u == v != w for u, v, w in zip(a, y, b))
    losses = sum(u == v != w for u, v, w in zip(b, y, a))
    n = wins + losses
    p = min(1, 2 * sum(comb(n, j) for j in range(min(wins, losses) + 1)) / 2**n)
    return dict(wins=wins, losses=losses, p=p)


def bridge(d, second, margin=False):
    y = d["labels"]
    pred = d["predictions"]
    n = 512 if margin else 256 if second else 128
    require(
        d["train"] == N
        and d["rank"] == RANK
        and d["revisions"] == [REV, KIMI, NEWS]
        and digest(d["sample"])
    )
    require(len(y) == n and Counter(y) == {i: n // 4 for i in range(4)})
    require(
        set(pred)
        == ARMS
        | ({"selective", "local", "random"} if margin else set())
        | ({"learned"} if second else {"coordinates", "scrambled", "mixture", "packed"})
    )
    focus = "selective" if margin else "learned" if second else "mixture"
    for values in [y, *pred.values()]:
        require(len(values) == n and all(type(i) is int and 0 <= i < 4 for i in values))
    counts = {k: sum(u == v for u, v in zip(a, y)) for k, a in pred.items()}
    pairs = {k: pair(pred[focus], v, y) for k, v in pred.items()}
    controls = ["ergo", "kimi"] + (["host", "nativeKimi"] if second else ["scrambled"])
    summary = dict(
        n=n,
        correct=counts,
        pairs=pairs,
        focus=focus,
        passes=all(counts[focus] > counts[k] for k in controls),
    )
    if second:
        w = d["weights"]
        require(len(w) == 3 and min(w) >= 0 and abs(sum(w) - 1) < 1e-5 and d["roundTrip"] is True)
        require(d["routes"] == [k for k, v in zip(("ergo", "kimi"), w[1:]) if v > 0])
        require(digest(d["bundleSHA256"]) and 0 < d["bundleBytes"] < 12 << 20)
        summary.update(weights=w, bundleBytes=d["bundleBytes"], ms=d["hostOnlyMs"])
    if margin:
        policy = d["policy"]
        mask = policy["requested"]
        require(len(mask) == n and all(type(i) is bool for i in mask) and 0 < sum(mask) < n)
        require(isfinite(policy["threshold"]) and policy["threshold"] >= 0)
        for i, called in enumerate(mask):
            expected = pred["equal" if called else "host"][i]
            require(pred["selective"][i] == expected)
            if not called:
                require(pred["local"][i] == expected)
        times = policy["times"]
        require(set(times) == {"host", "all", "selective"})
        require(all(len(ts) == 12 and all(0 < t < float("inf") for t in ts) for ts in times.values()))
        timing = {key: median(ts) for key, ts in times.items()}
        summary.update(
            timing=timing,
            calls=sum(mask),
            threshold=policy["threshold"],
            passes=(
                counts[focus] > max(counts["host"], counts["local"])
                and counts[focus] >= counts["equal"]
                and timing["selective"] < timing["all"]
            ),
        )
    for name in ("ergo", "kimi"):
        f = d[name]
        require(len(f["experts"]) == len(set(f["experts"])) == 4)
        for ids in (f["selected"], f["nativeSelected"]):
            require(len(ids) == n and all(type(i) is int and 0 <= i < 4 for i in ids))
        require(0 <= f["maxFoldNMSE"] <= 1e-6 and 0 <= f["int8NMSE"] < float("inf"))
        require(-1 <= f["alignedCos"] <= 1 and -1 <= f["shuffledCos"] <= 1)
        require(len(f["batchMs"]) == 7 and all(isfinite(t) and t > 0 for t in f["batchMs"]))
        summary[name] = dict(
            experts=f["experts"],
            uses=[
                sum(id_ == i and (not margin or mask[j]) for j, id_ in enumerate(f["selected"]))
                for i in range(4)
            ],
            agreement=sum(a == b for a, b in zip(f["selected"], f["nativeSelected"])),
            aligned=f["alignedCos"],
            shuffled=f["shuffledCos"],
            batchMs=median(f["batchMs"]),
            quantError=f["int8NMSE"],
        )
    summary["source"] = sum(d[s]["sourceBytes"] for s in ("ergo", "kimi"))
    summary["packed"] = d["encoderBytes"] + sum(
        d[s]["packedBytes"] + d[s]["routerBytes"] for s in ("ergo", "kimi")
    )
    return summary


def online(d, key):
    prompt, depth = PANEL[key]
    n = d["positions"]
    require(
        d["depth"] == len(d["steps"]) == depth and d["revision"] == REV and d["tokenizer"] == TOKENIZER
    )
    require(d["case"] == key and n == len(d["ids"]) and d["ids"][0] == 2 and 1 < n <= 20)
    require(0 <= d["peak"] <= 64 << 20 and 0 < d["charged"] <= ((96 if depth == 32 else 36) << 30))
    layers = []
    for i, s in enumerate(d["steps"]):
        require(s["layer"] == i)
        for name in ["inputs", "hashes"] + (["routes"] if i else []):
            require(set(s[name]) == {"live", "ordered"} and s[name]["live"] == s[name]["ordered"])
        outputs = s["hashes"]["live"]
        require(len(outputs) == n and all(map(digest, outputs)) and digest(s["inputs"]["live"]))
        if i:
            routes = s["routes"]["live"]
            require(len(routes) == n and all(len(r) == len(set(r)) == 8 for r in routes))
            union = {a for row in routes for a in row}
            require(all(type(a) is int and 0 <= a < 256 for a in union) and len(union) == s["experts"])
            require(0 <= s["active"] <= s["available"] == 4096 * len(union))
            require(0 <= s["sharedSkipped"] <= s["sharedBytes"] == 134217728)
        else:
            require(not s["routes"] and s["experts"] == 0)
        totals = {}
        for method in ("live", "ordered"):
            values = [s[k][method] for k in ("sharedMs", "expertMs")]
            require(all(isfinite(t) and t >= 0 for t in values))
            totals[method] = sum(values)
        layers.append(
            dict(
                **totals,
                experts=s["experts"],
                active=s["active"],
                available=s["available"],
                skipped=s["sharedSkipped"],
                built=s["builds"],
                last=outputs[-1],
            )
        )
    require(0 < sum(s["tensorBytes"] for s in d["steps"]) <= d["charged"])
    return dict(
        prompt=prompt,
        positions=n,
        seconds=d["seconds"],
        peak=d["peak"],
        charged=d["charged"],
        layers=layers,
        **{k: round(sum(s[k] for s in layers), 6) for k in ("live", "ordered")},
    )


def generate():
    first = read("hybrid-bridge")
    second = read("bank-portable")
    third = read("calls-margin")
    require(len({d["sample"] for d in (first, second, third)}) == 3)
    return dict(
        bridge=bridge(first, False),
        bank=bridge(second, True),
        margin=bridge(third, True, True),
        panel={key: online(read("online-" + key), key) for key in PANEL},
    )


if __name__ == "__main__":
    import sys

    path = ROOT / "docs" / "online.json"
    text = json.dumps(generate(), allow_nan=False, separators=(",", ":")) + "\n"
    if sys.argv[1:] == ["--write"]:
        path.write_text(text)
    else:
        require(path.read_text() == text)
