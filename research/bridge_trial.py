"""Predeclared translation test on public AG News snippets, no text or weights exported."""

import argparse
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

import numpy as np

from pagemoe.bridge import activate, augment, choose, coordinates, dispatch, fold, ridge, unit
from pagemoe.pages import FP4, scales, unpack
from pagemoe.prefix import prefix
from pagemoe.storage import REV, amazon
from research import foreign
from research.expert_trial import KEY, load
from research.live_union_trial import TOKENIZER

NEWS = "eb185aade064a813bc0b7f42de02595523103ca4"
N = 256
RANK = 64


def dataset(*, fresh=False, selective=False):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    with urlopen(
        f"https://huggingface.co/Amazon-FMR/Ergo/resolve/{REV}/tokenizer.json", timeout=90
    ) as f:
        raw = f.read(64 << 20)
    if sha256(raw).hexdigest() != TOKENIZER:
        raise ValueError("tokenizer mismatch")
    ergo = Tokenizer.from_str(raw.decode())
    kimi = foreign.tokenizer()
    seen = set()
    a, b, y = [], [], []
    digest = sha256()
    for part, limit in [("train", 64), ("test", 224 if selective else 96 if fresh else 32)]:
        url = f"https://huggingface.co/datasets/fancyzhx/ag_news/resolve/{NEWS}/data/{part}-00000-of-00001.parquet"
        with urlopen(url, timeout=90) as f:
            table = pq.read_table(io.BytesIO(f.read(32 << 20)))
        counts = [0] * 4
        for text, label in zip(table["text"].to_pylist(), table["label"].to_pylist()):
            if counts[label] == limit:
                continue
            t = " ".join(text.split()[:4])[:48]
            if not t or t.casefold() in seen:
                continue
            u = ergo.encode(t, add_special_tokens=False).ids
            v = kimi.encode_ordinary(t)
            if not 0 < min(len(u), len(v)) <= max(len(u), len(v)) <= 12:
                continue
            seen.add(t.casefold())
            counts[label] += 1
            if part == "test" and counts[label] <= (96 if selective else 32 if fresh else 0):
                continue
            digest.update(json.dumps([part, t, label, u, v]).encode())
            a.append([2] + u)
            b.append([163584] + v)
            y.append(label)
            if min(counts) == limit:
                break
        if min(counts) != limit:
            raise ValueError("incomplete dataset")
    return a, b, np.array(y), digest.hexdigest()


def pool(x, ids):
    return np.stack([row[1:].mean(0) for row in np.split(x, np.cumsum(list(map(len, ids)))[:-1])])


def decode(c, s):
    w = FP4[unpack(c)]
    w.reshape(len(w), -1, 32)[:] *= scales(s)[..., None]
    return w


def error(a, b):
    return float(np.square(a - b).sum() / max(np.square(b).sum(), 1e-20))


def family(name, z, h, shard, *, banks=None):
    ergo = name == "ergo"
    if ergo:
        g = shard.get(KEY + "gate_kernel")
        bias = shard.get(KEY + "router_bias")
    else:
        g = shard.weight("mlp.gate.weight").T
        bias = shard.weight("mlp.gate.e_score_correction_bias")
    scores = np.exp(-np.logaddexp(0, -(h[:N] @ g))) + bias
    top = np.argsort(-scores, kind="stable")[:, :8]
    indices = np.argsort(-np.bincount(top.ravel(), minlength=len(bias)), kind="stable")[:4]
    g, bias = g[:, indices], bias[indices]
    a = ridge(z[:N], h[:N])
    b = ridge(h[:N], z[:N, :-1])
    scrambled = ridge(z[:N], h[np.random.default_rng(17).permutation(N)])
    router = a @ g
    if banks is not None and not ergo:
        # Calibrate the restricted Kimi router using only translated training rows.
        bias = -np.exp(-np.logaddexp(0, -(z[:N] @ router))).mean(axis=0)
    ids, confidence = choose(z, router, bias)
    wrong, conf_wrong = choose(z, scrambled @ g, bias)
    native, _ = choose(h, g, bias)
    bank, control = [], []
    checks = []
    start = shard.bytes
    for j, i in enumerate(indices):
        print(name, int(i), flush=True)
        if ergo:
            u, s, d, t = load(shard, int(i))
            up, down, gate = decode(u, s), decode(d, t), None
            back = shard.get(KEY + "expert_output_norm.scale", int(i))[:, None] * b
            del u, s, d, t
        else:
            up, down, gate = [
                shard.weight(f"mlp.experts.{i}.{p}_proj.weight") for p in ("up", "down", "gate")
            ]
            back = b
        bank.append(fold(a, back, up, down, gate))
        if not ergo:
            control.append(fold(scrambled, back, up, down, gate))
        rows = z[ids == j]
        if len(rows):
            x = rows @ a
            exact = (activate(x @ up.T, None if gate is None else x @ gate.T) @ down.T) @ back
            checks.append(error(bank[-1](rows), exact))
        del up, down, gate
    if not np.isfinite(checks).all() or max(checks) > 1e-6:
        raise ValueError("folding error")
    packed = [item.pack() for item in bank]
    if banks is not None:
        from pagemoe.portable import Family

        banks.append(Family(indices.astype("i4"), router, bias, packed))
    result = dispatch(z, ids, bank)
    q = dispatch(z, ids, packed)
    times = []
    for _ in range(7):
        t = perf_counter()
        selected, _ = choose(z[N:], router, bias)
        dispatch(z[N:], selected, packed)
        times.append((perf_counter() - t) * 1000)

    def cosine(prediction):
        return float(
            np.mean(np.sum(unit(prediction[N:] - h[:N].mean(0)) * unit(h[N:] - h[:N].mean(0)), axis=1))
        )

    report = dict(
        experts=indices.tolist(),
        selected=ids[N:].tolist(),
        nativeSelected=native[N:].tolist(),
        alignedCos=cosine(z @ a),
        shuffledCos=cosine(z @ scrambled),
        sourceBytes=shard.bytes - start,
        routerBytes=router.nbytes + bias.nbytes,
        packedBytes=sum(item.nbytes for item in packed),
        foldedBytes=sum(item.nbytes for item in bank),
        maxFoldNMSE=max(checks),
        int8NMSE=error(q[N:], result[N:]),
        batchMs=times,
    )
    return (
        report,
        unit(result),
        unit(q),
        confidence,
        (None if ergo else (unit(dispatch(z, wrong, control)), conf_wrong)),
    )


def mix(x, y, cx, cy):
    alpha = np.exp(-np.logaddexp(0, 4 * (cy - cx)))
    return alpha * x + (1 - alpha) * y


def evaluate(x, y):
    train = x[:N]
    f = unit(x - train.mean(axis=0))
    weights = ridge(f[:N], np.eye(4, dtype="f")[y[:N]], 0.1)
    return (f[N:] @ weights).argmax(1).tolist()


def run():
    import pyarrow
    import tokenizers
    import tiktoken

    a, b, y, digest = dataset()
    print("sample", digest, sum(map(len, a)), sum(map(len, b)), flush=True)
    eh, _, eb = prefix(a, embedding_loader=foreign.embeddings)
    e = pool(eh, a)
    del eh
    print("Ergo", e.shape, eb, flush=True)
    kh, ks, kb = foreign.prefix(b)
    k = pool(kh, b)
    del kh
    print("Kimi", k.shape, kb, flush=True)
    encoder = coordinates(e[:N], RANK)
    z = augment(e) @ encoder
    er, x, qx, cx, _ = family("ergo", z, e, amazon(3))
    kr, v, qv, cv, (wrong, cw) = family("kimi", z, k, ks)
    arms = {
        "host": e,
        "nativeKimi": k,
        "coordinates": z[:, :-1],
        "ergo": x,
        "kimi": v,
        "equal": x + v,
        "mixture": mix(x, v, cx, cv),
        "scrambled": mix(x, wrong, cx, cw),
        "packed": mix(qx, qv, cx, cv),
    }
    predictions = {key: evaluate(value, y) for key, value in arms.items()}
    print({key: int(sum(y[N:] == value)) for key, value in predictions.items()})
    return dict(
        commit=os.environ.get("GITHUB_SHA"),
        revisions=[REV, foreign.KIMI, NEWS],
        sample=digest,
        versions=[np.__version__, pyarrow.__version__, tokenizers.__version__, tiktoken.__version__],
        train=N,
        rank=RANK,
        labels=y[N:].tolist(),
        predictions=predictions,
        encoderBytes=encoder.nbytes,
        prefixBytes=[eb, kb],
        ergo=er,
        kimi=kr,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fetch", action="store_true", required=True)
    p.add_argument("--record", type=Path, required=True)
    args = p.parse_args()
    data = json.dumps(run(), allow_nan=False, separators=(",", ":")).encode()
    with args.record.open("xb") as f:
        f.write(data)
    print(sha256(data).hexdigest())
