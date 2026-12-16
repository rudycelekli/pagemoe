"""Build a local folded expert bank. Only aggregate metadata and decisions go into the record."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np

from pagemoe.bridge import coordinates, augment
from pagemoe.portable import Portable, Readout
from pagemoe.prefix import prefix
from pagemoe.storage import amazon, REV
from research import foreign
from research.bridge_trial import N, RANK, NEWS, dataset, pool, family, evaluate


def calibrate(features, targets):
    # Out-of-fold scores for supervised readouts. Unsupervised maps use the full training split.
    scores = np.empty((len(features), len(targets), 4), "f")
    group = np.random.default_rng(71).permutation(len(targets)) % 4
    for i, x in enumerate(features):
        for j in range(4):
            mask = group == j
            scores[i, mask] = Readout.fit(x[~mask], targets[~mask])(x[mask])
    grid = [(a, b, 20 - a - b) for a in range(20, -1, -1) for b in range(20 - a, -1, -1)]
    weights = np.array(grid, "f") / 20
    loss = ((weights @ scores.reshape(len(features), -1) - targets.ravel()) ** 2).mean(1)
    return weights[loss.argmin()]


def conditional(model, host, train, targets, pred):
    # Threshold uses only training readout folds, fixed before evaluating test rows.
    group = np.random.default_rng(71).permutation(len(targets)) % 4
    gaps = []
    for i in range(4):
        mask = group == i
        scores = Readout.fit(train[~mask], targets[~mask])(train[mask])
        top = np.sort(scores, axis=1)
        gaps.extend(top[:, -1] - top[:, -2])
    threshold = float(np.median(gaps))
    answers, ids = model.selective(host, threshold)
    no_kimi, _ = model.selective(host, threshold, foreign=False)
    requested = ids.get("kimi", np.full(len(host), -1)) >= 0
    if not np.array_equal(answers.argmax(1), np.where(requested, pred["equal"], pred["host"])):
        raise ValueError("selective evaluation mismatch")
    random = np.random.default_rng(173).permutation(requested)
    pred.update(
        selective=answers.argmax(1).tolist(),
        local=no_kimi.argmax(1).tolist(),
        random=np.where(random, pred["equal"], pred["host"]).tolist(),
    )
    times = {key: [] for key in ("host", "all", "selective")}
    paths = [
        ("host", lambda: model.heads[0](host)),
        ("all", lambda: model.selective(host, 1e9)),
        ("selective", lambda: model.selective(host, threshold)),
    ]
    for i in range(12):
        for key, call in paths[i % 3 :] + paths[: i % 3]:
            start = perf_counter()
            call()
            times[key].append((perf_counter() - start) * 1000)
    return dict(threshold=threshold, requested=requested.tolist(), times=times)


def run(path, selective=False):
    a, b, y, digest = dataset(fresh=True, selective=selective)
    print("sample", digest, len(y), flush=True)
    eh, _, eb = prefix(a, embedding_loader=foreign.embeddings)
    e = pool(eh, a)
    del eh
    kh, ks, kb = foreign.prefix(b)
    k = pool(kh, b)
    del kh
    encoder = coordinates(e[:N], RANK)
    z = augment(e) @ encoder
    banks = []
    er, _, x, _, _ = family("ergo", z, e, amazon(3), banks=banks)
    kr, _, v, _, _ = family("kimi", z, k, ks, banks=banks)
    features = [e, x, v]
    train = [f[:N] for f in features]
    targets = np.eye(4, dtype="f")[y[:N]]
    weights = calibrate(train, targets)
    heads = tuple(Readout.fit(f, targets) for f in train)
    model = Portable(encoder, tuple(banks), heads, weights)
    model.save(path)
    loaded = Portable.load(path)
    start = perf_counter()
    scores, routes = loaded.predict(e[N:])
    ms = (perf_counter() - start) * 1000
    original, ids = model.predict(e[N:])
    if not np.array_equal(scores, original) or not all(np.array_equal(routes[j], ids[j]) for j in ids):
        raise ValueError("round trip mismatch")
    parts = np.stack([head(f[N:]) for head, f in zip(heads, features)])
    if not np.allclose(np.einsum("i,ijk->jk", weights, parts), scores, rtol=1e-4, atol=1e-5):
        raise ValueError("host-only prediction mismatch")
    predictions = {
        name: result.argmax(1).tolist() for name, result in zip(("host", "ergo", "kimi"), parts)
    }
    predictions.update(
        nativeKimi=evaluate(k, y),
        equal=parts.mean(0).argmax(1).tolist(),
        learned=scores.argmax(1).tolist(),
    )
    policy = conditional(loaded, e[N:], e[:N], targets, predictions) if selective else None
    print(weights, {key: int(sum(y[N:] == v)) for key, v in predictions.items()})
    return dict(
        commit=os.environ.get("GITHUB_SHA"),
        revisions=[REV, foreign.KIMI, NEWS],
        sample=digest,
        train=N,
        rank=RANK,
        labels=y[N:].tolist(),
        predictions=predictions,
        weights=weights.tolist(),
        policy=policy,
        routes=list(routes),
        bundleBytes=path.stat().st_size,
        bundleSHA256=sha256(path.read_bytes()).hexdigest(),
        roundTrip=True,
        hostOnlyMs=ms,
        encoderBytes=encoder.nbytes,
        prefixBytes=[eb, kb],
        ergo=er,
        kimi=kr,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true", required=True)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--record", type=Path, required=True)
    p.add_argument("--selective", action="store_true")
    args = p.parse_args()
    if args.bank.exists() or args.record.exists():
        p.error("use new paths")
    data = json.dumps(run(args.bank, args.selective), allow_nan=False, separators=(",", ":")).encode()
    with args.record.open("xb") as f:
        f.write(data)
    print(sha256(data).hexdigest())
