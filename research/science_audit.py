"""Rebuild the aggregate science dashboard from immutable, question-free traces."""

from collections import Counter
from hashlib import sha256
from math import comb, isfinite
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from pagemoe.adapters import MODELS
from research.advice_replay import audit
from research.science_team import ARMS, NAMES, TASKS, TOOLS, policy, participants, rank
from research.science_advice import PRIOR, DATA, decisions
from research.science_trial import REV
from research.science_tables import submit

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "science-team"
HASHES = dict(
    spin="f0be0c4d91267256be25c121837db4fdeee509181f7d86b7fa06dea9c703fea1",
    tables="9037b6ed43a342e4e757ce5b14b3fc4414288ff9a50c2d90737fa108b4798407",
)
COMMIT = "cdd4a531d59ac5998ce2015c88fbaeae81088b50"


def require(condition):
    if not condition:
        raise ValueError("inconsistent science evidence")


def positive(x):
    return type(x) in (int, float) and isfinite(x) and x > 0


def paired(rows, method, other):
    plus = minus = 0
    for r in rows:
        a = r["pred"][method] == r["answer"]
        b = r["pred"][other] == r["answer"]
        plus += a and not b
        minus += b and not a
    n = plus + minus
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(plus, minus) + 1)) / 2**n)
    return dict(fixes=plus, harms=minus, p=p)


def advice_screen(data, transfer):
    require(
        data["source"] == transfer["source"] == DATA
        and data["calibration"] == sha256(PRIOR.read_bytes()).hexdigest()
    )
    old = json.loads(PRIOR.read_bytes())["decisions"]
    rows = data["rows"]
    require(
        len(rows) == len(transfer["predictions"]) == 84 and len({r["id"] for r in rows + old}) == 154
    )
    subjects = Counter(r["category"] for r in rows)
    require(subjects == {r["category"]: 6 for r in old})
    require(set(transfer["weights"]) == set(subjects))
    require(all(len(bytes.fromhex(w)) == 28 for w in transfer["weights"].values()))
    require(len(data["workers"]) == 2)
    for name, worker in zip(NAMES, data["workers"]):
        require(worker["revisions"] == {name: MODELS[name].revision} and worker["windowMiB"] == 8)
        require(positive(worker["peakBytes"]) and positive(worker["seconds"]))
    outcomes = []
    for d, extra in zip(rows, transfer["predictions"]):
        require(len(d["calls"]) == 2 and len(extra) == 2)
        scores = [c["scores"] for c in d["calls"]]
        n = len(scores[0])
        require(
            3 <= n <= 10
            and len(scores[1]) == n
            and all(type(j) is int and j in range(n) for j in [d["answer"], *extra])
        )
        require(all(abs(sum(s) - 1) < 1e-6 and all(0 <= v <= 1 for v in s) for s in scores))
        pred, msg = decisions(scores, old, d["category"])
        require(pred == d["pred"] and msg == d["advice"])
        outcomes.append(
            dict(answer=d["answer"], pred=dict(pred, distilled=extra[0], scrambled=extra[1]))
        )
    totals = {m: sum(r["pred"][m] == r["answer"] for r in outcomes) for m in outcomes[0]["pred"]}
    tests = {
        a + "-" + b: paired(outcomes, a, b)
        for a, b in [
            ("relay", "receiver"),
            ("relay", "donor"),
            ("relay", "shifted"),
            ("distilled", "receiver"),
            ("distilled", "scrambled"),
        ]
    }
    comparisons = [tests["distilled-" + b] for b in ("receiver", "scrambled")]
    ps = sorted(t["p"] for t in comparisons)
    return dict(
        correct=totals,
        pairs=tests,
        transferPass=all(t["fixes"] > t["harms"] for t in comparisons)
        and ps[0] <= 0.025
        and ps[1] <= 0.05,
        bytes=sum(len(r["advice"]) // 2 for r in rows),
        exact=sum(r["pred"]["relay"] == r["pred"]["float"] for r in outcomes),
        seconds=sum(w["seconds"] for w in data["workers"]),
        peak=max(w["peakBytes"] for w in data["workers"]),
    )


def grade(row, task, arm):
    require(
        (row["task"], row["problem"], row["arm"], row["instruction"])
        == (TASKS[task], task, arm, HASHES[task])
    )
    require(
        row["revision"] == REV
        and row["harbor"] == "0.25.0"
        and row["commit"] == COMMIT
        and row["run"] == "49914960517"
    )
    require(row["tool"] == sha256(Path(TOOLS[task].__file__).read_bytes()).hexdigest())
    require(type(row["reward"]) in (int, float) and row["reward"] in (0, 1))
    require(
        positive(row["inferenceSeconds"])
        and positive(row["agentSeconds"])
        and row["agentSeconds"] >= row["inferenceSeconds"]
    )
    require(row.get("engine", "stream") == "stream")
    for n, r in zip(participants(arm), row["records"]):
        require(
            r["windowMiB"] == 8
            and r["revisions"] == {n: MODELS[n].revision}
            and positive(r["peakBytes"])
        )
    require(row["selected"] == policy(arm, row["records"]))
    s = row["submission"]
    require(re.fullmatch("[0-9a-f]{64}", s["digest"]) and type(s["metric"]) is int)
    if task == "tables":
        with TemporaryDirectory() as directory:
            require(s == submit(row["selected"], Path(directory) / "check.py"))
    else:
        require(s["certifiedBeforeSearch"] in range(7))
    return dict(
        grade=int(row["reward"]),
        selected=row["selected"],
        seconds=row["agentSeconds"],
        peak=max([r["peakBytes"] for r in row["records"]], default=0),
        metric=s["metric"],
    )


def replay(control, branch, mac, trials):
    require(control["instructions"] == HASHES)
    m = control["measures"]
    require(set(m) == {"mapped", *NAMES, *("stream-" + n for n in NAMES)})
    compare = {}
    for mode, parts in {
        "mapped": [m["mapped"]],
        "stream": [m["stream-" + n] for n in NAMES],
        **{n: [m[n]] for n in NAMES},
        "branch": list(branch.values()),
        "mac": list(mac.values()),
    }.items():
        require(all(positive(r["peakBytes"]) and positive(r["seconds"]) for r in parts))
        compare[mode] = dict(
            peak=max(r["peakBytes"] for r in parts), seconds=sum(r["seconds"] for r in parts)
        )
    for mode, record in [("branch", branch), ("mac", mac)]:
        require(set(record) == set(NAMES))
        for n in NAMES:
            require(set(record[n]["tasks"]) == set(TASKS))
            for t in record[n]["tasks"].values():
                require(
                    positive(t["projectionBytes"])
                    and positive(t["seconds"])
                    and 0 <= t["packedPeak"] <= 12 * 2**20
                    and t["savedTokens"] == t["sharedTokens"]
                )
        compare[mode]["bytes"] = sum(
            t["projectionBytes"] for n in NAMES for t in record[n]["tasks"].values()
        )
    compare["stream"]["bytes"] = sum(m["stream-" + n]["projectionBytes"][n] for n in NAMES)
    agreements = 0
    same_rank = 0
    for n in NAMES:
        for k in ("mapped", n, "stream-" + n):
            require(m[k]["revisions"][n] == MODELS[n].revision and len(m[k]["calls"][n]) == 4)
            require(m[k]["windowMiB"] == (8 if k.startswith("stream-") else 0))
        for i, t in enumerate(TASKS):
            original = m["mapped"]["calls"][n][2 * i : 2 * i + 2]
            for record in (branch, mac):
                require(record[n]["revision"] == MODELS[n].revision)
                item = record[n]["tasks"][t]
                require(item["instruction"] == HASHES[t] and len(item["calls"]) == 2)
                require(
                    item["kvBytes"]
                    == max(c["tokens"] for c in item["calls"]) * MODELS[n].kv_bytes // MODELS[n].layers
                )
            for other in (
                m[n]["calls"][n][2 * i : 2 * i + 2],
                m["stream-" + n]["calls"][n][2 * i : 2 * i + 2],
            ):
                require(
                    [(c["tokens"], c["scores"]) for c in original]
                    == [(c["tokens"], c["scores"]) for c in other]
                )
            for a, b in zip(original, branch[n]["tasks"][t]["calls"]):
                require(a["tokens"] == b["tokens"])
                agreements += a["scores"] == b["scores"]
            ranks = [
                rank(q)
                for q in (
                    original,
                    branch[n]["tasks"][t]["calls"],
                    mac[n]["tasks"][t]["calls"],
                    trials[t][n]["records"][0]["calls"][n],
                    trials[t]["relay"]["records"][NAMES.index(n)]["calls"][n],
                )
            ]
            same_rank += all(r == ranks[0] for r in ranks)
    for k in ("stream", "branch"):
        compare[k]["memoryPass"] = (
            compare[k]["peak"] <= 256 * 2**20 and compare[k]["peak"] * 2 <= compare["mapped"]["peak"]
        )
    return dict(methods=compare, equal=agreements, rankings=same_rank)


def synthetic(merge, repair, official):
    policies = {a: official["spin"][a]["selected"] for a in ARMS}
    methods = (*ARMS, "mixed")
    summary = {}
    for data in (merge, repair):
        require(data["policies"] == policies and len(data["rows"]) == 64)
        require(all(set(r) == set(methods) for r in data["rows"]))
    for name in methods:
        m = [r[name] for r in merge["rows"]]
        r = [r[name] for r in repair["rows"]]
        require(all(c <= min(a, b) for a, b, c in m))
        require(
            all(
                max(d[key] for key in ("guided", "uniform", "shuffled", "weak")) <= d["parent"]
                for d in r
            )
        )
        wins = sum(d["guided"] < d["shuffled"] for d in r)
        losses = sum(d["guided"] > d["shuffled"] for d in r)
        n = wins + losses
        summary[name] = dict(
            merged=sum(c < min(a, b) for a, b, c in m),
            means={
                k: sum(d[k] for d in r) / 64 for k in ("guided", "shuffled", "parent", "weak", "uniform")
            },
            wins=wins,
            losses=losses,
            p=min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2**n),
        )
    return summary


def report():
    def read(key):
        return json.loads((BASE / (key + ".json")).read_bytes())

    manifest = json.loads((BASE / "manifest.json").read_bytes())
    require(
        set(manifest)
        == {f"{t}-{a}.json" for t in TASKS for a in ARMS}
        | {
            k + ".json"
            for k in (
                "control",
                "mac-control",
                "branch",
                "local-branch",
                "merge",
                "repair",
                "transfer",
                "advice",
            )
        }
    )
    for f, digest in manifest.items():
        require(
            re.fullmatch(r"[a-z0-9-]+\.json", f)
            and sha256((BASE / f).read_bytes()).hexdigest() == digest
        )
    trials = {t: {a: read(t + "-" + a) for a in ARMS} for t in TASKS}
    official = {t: {a: grade(trials[t][a], t, a) for a in ARMS} for t in TASKS}
    mac = replay(read("mac-control"), read("local-branch"), read("local-branch"), trials)
    del mac["methods"]["mac"]
    return dict(
        mac=mac,
        official=official,
        synthetic=synthetic(read("merge"), read("repair"), official),
        advice=advice_screen(read("advice"), read("transfer")),
        refinement=audit(read("advice")),
        memory=replay(read("control"), read("branch"), read("local-branch"), trials),
    )


if __name__ == "__main__":
    path = ROOT / "docs/science-team.json"
    data = json.dumps(report(), allow_nan=False, separators=(",", ":")) + "\n"
    if sys.argv[1:] == ["--write"]:
        path.write_text(data)
    else:
        require(path.read_text() == data)
