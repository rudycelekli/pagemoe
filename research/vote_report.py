"""Validate the raw public decision records, then generate the browser's table."""

from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from statistics import median
from research.online_report import pair, require, digest
from research.vote_trial import NEWS, FIT, CAL, TEST, VOCAB, SOURCES
from pagemoe.adapters import MODELS
from pagemoe.storage import REV
from research.foreign import KIMI

ROOT = Path(__file__).resolve().parents[1]
PINS = {
    "mac": "80be9f870dcd60e1a9fa12e03cd3bee8aa89f1d1c641059ed31f3af71096735d",
    "hosted": "09173e39415b6d7df76c5180a9b3d67889a563ad4f4c08a288f203f3a0b23932",
}


def analyze(d, names):
    require(d["dataset"] == NEWS and [d["fit"], d["cal"]] == [FIT, CAL])
    require(
        digest(d["sample"])
        and digest(d["digest"])
        and len(d["files"]) == 2
        and all(map(digest, d["files"]))
    )
    require(d["words"] == VOCAB and 0 < d["seen"] < VOCAB)
    require(6 + 7 * VOCAB <= d["bankBytes"] <= 6 + 29 * VOCAB)
    require(list(d["sources"]) == list(names))
    for k in names:
        rev = REV if k == "ergo" else KIMI if k == "kimi" else MODELS[k].revision
        require(d["versions"][k] == rev)
        info = d["sources"][k]
        require(info["width"] > 0 and info["sourceBytes"] > 0 and 0 <= info["maxError"] <= 0.001)
    y, p = d["labels"], d["predictions"]
    require(len(y) == TEST and all(y.count(i) == TEST // 4 for i in range(4)))
    arms = ["words", *names]
    single = [*arms, *("alone_" + k for k in arms)]
    require(set(p) == set(single) | {"omit_" + k for k in arms} | {"equal", "global", "routed", "int8"})
    require(d["js"]["predictions"] == p["int8"] and 0 < d["js"]["ms"] < float("inf"))
    for seq in [y, *p.values()]:
        require(len(seq) == TEST and all(type(a) is int and -1 <= a < 4 for a in seq))
    require(
        len(d["weights"]) == 2
        and all(
            len(row) == len(arms) and all(isfinite(a) and a >= 0 for a in row) for row in d["weights"]
        )
    )
    require(len(d["runMs"]) == 7 and all(isfinite(t) and t > 0 for t in d["runMs"]))
    require(
        isfinite(d["buildSeconds"])
        and d["buildSeconds"] > 0
        and isfinite(d["loadMs"])
        and d["loadMs"] > 0
    )
    correct = {k: sum(a == b for a, b in zip(y, v)) for k, v in p.items()}
    strongest = max(single, key=correct.get)
    paired = {key: pair(p["int8"], v, y) for key, v in p.items()}
    agree = sum(a == b for a, b in zip(p["int8"], p["routed"]))
    passes = (
        correct["int8"] > correct[strongest] and agree >= 0.99 * TEST and d["bankBytes"] < 512 * 1024
    )
    return dict(
        total=TEST,
        correct=correct,
        paired=paired,
        agreement=agree,
        abstain=p["int8"].count(-1),
        strongest=strongest,
        passes=passes,
        build=d["buildSeconds"],
        load=d["loadMs"],
        warm=median(d["runMs"]),
        words=d["words"],
        size=d["bankBytes"],
        weights=d["weights"],
        arms=arms,
        matrix=[
            [
                sum(label == i and guess == j for label, guess in zip(y, p["int8"]))
                for j in [0, 1, 2, 3, -1]
            ]
            for i in range(4)
        ],
    )


def replicate(original):
    raw = (ROOT / "results/votes-replication.json").read_bytes()
    require(
        sha256(raw).hexdigest() == "8132e460de5e36c898de516c052c0e8d13d15ad17c779558f03e407427a78330"
    )
    data = json.loads(raw)
    y = data["labels"]
    predictions = data["predictions"]
    require(data["bank"] == original["digest"] and y[:TEST] == original["labels"])
    require(predictions["votes"][:TEST] == original["predictions"]["int8"])
    require(set(predictions) == {"votes", "word", "char_wb"} and len(y) == TEST + 1024)
    require(all(y[TEST:].count(i) == 256 for i in range(4)))
    require(
        all(
            len(p) == len(y) and all(type(i) is int and -1 <= i < 4 for i in p)
            for p in predictions.values()
        )
    )
    return dict(
        correct={k: sum(a == b for a, b in zip(v[TEST:], y[TEST:])) for k, v in predictions.items()},
        pairs={k: pair(predictions["votes"][TEST:], v[TEST:], y[TEST:]) for k, v in predictions.items()},
    )


def generate():
    rows = {}
    reference = None
    for key, names in [("hosted", SOURCES), ("mac", ("qwen3", "qwen25", "coder", "smol"))]:
        data = (ROOT / "results" / f"votes-{key}.json").read_bytes()
        require(sha256(data).hexdigest() == PINS[key])
        d = json.loads(data)
        if reference:
            require(all(d[k] == reference[k] for k in ["sample", "files", "labels"]))
        reference = d
        rows[key] = analyze(d, names)
        if key == "mac":
            rows[key]["additional"] = replicate(d)
    return rows


if __name__ == "__main__":
    import sys

    summary = json.dumps(generate(), allow_nan=False, separators=(",", ":")) + "\n"
    path = ROOT / "docs" / "votes.json"
    if sys.argv[1:] == ["--write"]:
        path.write_text(summary)
    else:
        require(path.read_text() == summary)
