"""Compile several frozen embedding projections to an offline word vote bank."""

import argparse
from collections import Counter
from hashlib import sha256
import io
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

import numpy as np
from pagemoe.adapters import MODELS
from pagemoe.bridge import ridge, unit
from pagemoe.qwen import Decoder, decode_rows
from pagemoe.storage import REV, amazon
from pagemoe.votes import classify, pack, unpack, words, TOPICS
from research import foreign
from research.bridge_trial import NEWS, TOKENIZER

FIT = 2048
CAL = 1024
TEST = 2048
VOCAB = 32768
SOURCES = ("ergo", "kimi", "qwen3", "deepseek", "smol")


def corpus(root, *, reserve=0):
    import pyarrow.parquet as pq

    counts = Counter()
    seen = set()
    texts = []
    labels = []
    hashes = []
    for part, size in [("train", 18585438), ("test", 1234829)]:
        if root:
            data = (root / (part + ".parquet")).read_bytes()
        else:
            url = f"https://huggingface.co/datasets/fancyzhx/ag_news/resolve/{NEWS}/data/{part}-00000-of-00001.parquet"
            with urlopen(url, timeout=120) as f:
                data = f.read(size + 1)
        if len(data) != size:
            raise ValueError("dataset length")
        hashes.append(sha256(data).hexdigest())
        table = pq.read_table(io.BytesIO(data))
        if part == "test":
            table = table.slice(4096)
        records = []
        for text, label in zip(table["text"].to_pylist(), table["label"].to_pylist()):
            row = tuple(words(text))
            if not row or row in seen:
                continue
            seen.add(row)
            if part == "train":
                counts.update(row)
            records.append((text, label))
        rng = np.random.default_rng(724 if part == "train" else 725)
        rng.shuffle(records)
        for n in [FIT, CAL] if part == "train" else ([TEST, reserve] if reserve else [TEST]):
            cap = [n // 4] * 4
            rest = []
            for text, label in records:
                if cap[label]:
                    texts.append(text)
                    labels.append(label)
                    cap[label] -= 1
                else:
                    rest.append((text, label))
            if any(cap):
                raise ValueError("panel incomplete")
            records = rest
    vocab = sorted(counts, key=lambda w: (-counts[w], w))[:VOCAB]
    ids = {w: i for i, w in enumerate(vocab)}
    rows = [[ids[w] for w in words(text) if w in ids] for text in texts]
    return texts, np.array(labels), vocab, rows, hashes


def embeddings(name, vocab, cache):
    if name not in ("ergo", "kimi"):
        spec = MODELS[name]
        model = Decoder(cache / name if cache else None, spec)
        tokens = [model.tokenizer.encode(" " + w, add_special_tokens=False).ids for w in vocab]

        def block(ids):
            return decode_rows(
                *(x[ids] for x in model.tensors("model.embed_tokens")), spec.bits, model.fp16
            )

        source = spec.weight_bytes
    else:
        if name == "ergo":
            from tokenizers import Tokenizer

            with urlopen(
                f"https://huggingface.co/Amazon-FMR/Ergo/resolve/{REV}/tokenizer.json", timeout=90
            ) as f:
                raw = f.read(64 << 20)
            if sha256(raw).hexdigest() != TOKENIZER:
                raise ValueError("unexpected tokenizer")
            tokenizer = Tokenizer.from_str(raw.decode())
            tokens = [tokenizer.encode(" " + w, add_special_tokens=False).ids for w in vocab]
            shard, key = amazon(1), "tok_embeddings.weight"
        else:
            tok = foreign.tokenizer()
            tokens = [tok.encode_ordinary(" " + w) for w in vocab]
            shard, key = foreign.KimiShard(0), "model.embed_tokens.weight"
        unique = sorted({i for row in tokens for i in row})
        table = foreign.embeddings(shard, key, [unique])
        source = shard.bytes

        def block(ids):
            return np.stack([table[i] for i in ids])

    if not all(tokens):
        raise ValueError("empty encoding")
    features = None
    for start in range(0, len(tokens), 512):
        group = tokens[start : start + 512]
        lengths = np.array(list(map(len, group)))
        flat = np.fromiter((i for row in group for i in row), dtype=np.intp)
        batch = np.add.reduceat(block(flat), np.cumsum(lengths) - lengths, axis=0) / lengths[:, None]
        if features is None:
            features = np.empty((len(vocab), batch.shape[1]), "f")
        features[start : start + len(group)] = batch
    return features, source


def aggregate(rows, x):
    out = np.zeros((len(rows), x.shape[1]), "f")
    for i, r in enumerate(rows):
        if r:
            out[i] = x[r].sum(axis=0)
    return out


def project(x, rows, target, idf):
    # Each term is independent. Move the linear readout before the document sum.
    x -= x.mean(0)
    for i in range(0, len(x), 512):
        x[i : i + 512] = unit(x[i : i + 512]) * idf[i : i + 512, None]
    train = aggregate(rows[:FIT], x)
    length = np.linalg.norm(train, axis=1, keepdims=True)
    head = ridge(train / np.maximum(length, 1e-8), target, 0.4)
    votes = x @ head
    direct = aggregate(rows[FIT:], x) @ head
    compiled = aggregate(rows[FIT:], votes)
    delta = float(np.max(abs(direct - compiled)))
    if not np.isfinite(delta) or delta > 1e-3:
        raise ValueError("projection mismatch")
    return votes, delta


def normalize(rows, table):
    # Calibrate logit magnitude without seeing any evaluation rows.
    score = aggregate(rows[FIT : FIT + CAL], table)
    scale = np.sqrt(np.mean(score**2))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("degenerate scores")
    return table / scale


def blend(tables, rows, labels, seen):
    # Learn separate score contributions for words seen and unseen in supervised fitting.
    valid = rows[FIT : FIT + CAL]
    panels = [aggregate(valid, table * mask[:, None]) for mask in (seen, ~seen) for table in tables]
    design = np.stack(panels, axis=-1).reshape(-1, len(panels)).astype("d")
    y = (np.eye(4)[labels[FIT : FIT + CAL]] - 0.25).ravel()
    gram = design.T @ design
    gram.flat[:: len(gram) + 1] += 0.01 * np.trace(gram) / len(gram)
    rhs = design.T @ y
    step = 1 / np.linalg.eigvalsh(gram)[-1]
    coeff = np.zeros(len(gram))
    for _ in range(600):
        coeff = np.maximum(0, coeff - step * (gram @ coeff - rhs))
    coeff = coeff.reshape(2, len(tables))
    mixed = np.zeros_like(tables[0])
    for w, mask in zip(coeff, (seen, ~seen)):
        for c, table in zip(w, tables):
            mixed[mask] += float(c) * table[mask]
    return mixed, coeff


def decisions(scores):
    result = scores.argmax(1)
    result[(scores == scores.max(1, keepdims=True)).sum(1) != 1] = -1
    return result.tolist()


def run(names, root, cache, path):
    start = perf_counter()
    texts, y, vocab, rows, hashes = corpus(root)
    n = len(vocab)
    test = rows[FIT + CAL :]
    training = rows[:FIT]
    counts = np.zeros((n, 4), "f")
    for r, label in zip(training, y):
        counts[r, label] += 1
    seen = counts.sum(1) > 0
    idf = np.log((FIT + 1) / (counts.sum(1) + 1)).astype("f") + 1
    target = (np.eye(4)[y[:FIT]] - 0.25).astype("f")
    raw = np.log(counts + 1)
    tables = {"words": normalize(rows, raw - raw.mean(1, keepdims=True))}
    info = {}
    for name in names:
        print("Reading", name, flush=True)
        x, size = embeddings(name, vocab, cache)
        table, delta = project(x, rows, target, idf)
        info[name] = dict(sourceBytes=size, width=x.shape[1], maxError=delta)
        tables[name] = normalize(rows, table)
        del x
        print(name, info[name], flush=True)
    parts = list(tables.values())
    mixed, weights = blend(parts, rows, y, seen)
    global_mix, _ = blend(parts, rows, y, np.ones_like(seen))
    extra = {}
    for i, name in enumerate(list(tables)):
        own, _ = blend([parts[i]], rows, y, seen)
        without, _ = blend(parts[:i] + parts[i + 1 :], rows, y, seen)
        extra["alone_" + name] = decisions(aggregate(test, own))
        extra["omit_" + name] = decisions(aggregate(test, without))
    tables["equal"] = np.mean(parts, axis=0)
    tables["global"] = global_mix
    tables["routed"] = mixed
    # One global multiplier keeps the relative magnitudes of different words.
    quantized = np.rint(mixed * (127 / abs(mixed).max())).clip(-127, 127).astype("i1")
    raw = pack(dict(zip(vocab, quantized)))
    pred = {name: decisions(aggregate(test, table)) for name, table in tables.items()}
    pred["int8"] = decisions(aggregate(test, quantized))
    pred.update(extra)
    with path.open("xb") as f:
        f.write(raw)
    build = perf_counter() - start
    before = perf_counter()
    bank = unpack(path.read_bytes())
    load = perf_counter() - before
    elapsed = []
    for _ in range(7):
        begin = perf_counter()
        results = [classify(bank, t)["topic"] for t in texts[-TEST:]]
        elapsed.append((perf_counter() - begin) * 1000)
        if [TOPICS.index(v) if v else -1 for v in results] != pred["int8"]:
            raise ValueError("standalone mismatch")
    js = json.loads(
        subprocess.check_output(
            ["node", "research/vote_check.mjs", str(path)],
            input=json.dumps(texts[-TEST:]).encode(),
            timeout=60,
        )
    )
    if js["predictions"] != pred["int8"]:
        raise ValueError("JavaScript mismatch")
    print({k: int(sum(y[-TEST:] == v)) for k, v in pred.items()})
    return dict(
        commit=os.environ.get("GITHUB_SHA"),
        dataset=NEWS,
        js=js,
        versions={
            name: (REV if name == "ergo" else foreign.KIMI if name == "kimi" else MODELS[name].revision)
            for name in names
        },
        files=hashes,
        sample=sha256(json.dumps([texts, y.tolist()]).encode()).hexdigest(),
        fit=FIT,
        cal=CAL,
        words=n,
        seen=int(seen.sum()),
        sources=info,
        weights=weights.tolist(),
        labels=y[-TEST:].tolist(),
        predictions=pred,
        bankBytes=len(raw),
        digest=sha256(raw).hexdigest(),
        buildSeconds=build,
        loadMs=load * 1000,
        runMs=elapsed,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true")
    p.add_argument("--cache", type=Path)
    p.add_argument("--dataset", type=Path)
    p.add_argument("--names", nargs="+", choices=(*SOURCES, "qwen25", "coder"), default=list(SOURCES))
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--record", type=Path, required=True)
    a = p.parse_args()
    if not a.fetch and (not a.cache or not a.dataset or set(a.names) & {"ergo", "kimi"}):
        p.error("remote data requires --fetch")
    if len(set(a.names)) != len(a.names) or a.record.exists() or a.bank.exists() or a.bank == a.record:
        p.error("use distinct models and new output paths")
    data = json.dumps(
        run(a.names, a.dataset, a.cache, a.bank), separators=(",", ":"), allow_nan=False
    ).encode()
    with a.record.open("xb") as f:
        f.write(data)
    print(sha256(data).hexdigest())
