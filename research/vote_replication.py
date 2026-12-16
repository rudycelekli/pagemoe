"""Test a frozen local word bank and two classical baselines on a fresh remainder."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from pagemoe.votes import words, classify, unpack, TOPICS
from research.vote_trial import corpus, FIT, CAL, TEST


def run(bank, root):
    import sklearn
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.svm import LinearSVC

    original = json.loads(Path("results/votes-mac.json").read_bytes())
    if sha256(bank).hexdigest() != original["digest"]:
        raise ValueError("expected original Mac bank")
    table = unpack(bank)
    texts, y, _, _, files = corpus(root, reserve=1024)
    cut = FIT + CAL
    if (
        files != original["files"]
        or sha256(json.dumps([texts[:-1024], y[:-1024].tolist()]).encode()).hexdigest()
        != original["sample"]
    ):
        raise ValueError("split mismatch")
    x = [" ".join(words(t)) for t in texts]
    labels = [classify(table, t)["topic"] for t in texts[cut:]]
    votes = [TOPICS.index(v) if v else -1 for v in labels]
    if votes[:TEST] != original["predictions"]["int8"] or set(x[-1024:]) & set(x[:-1024]):
        raise ValueError("replay or split mismatch")
    preds = {"votes": votes}
    for analyzer, limits in [("word", (1, 1)), ("char_wb", (3, 5))]:
        vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=limits)
        train = vectorizer.fit_transform(x[:cut])
        model = LinearSVC(C=1, random_state=724).fit(train, y[:cut])
        preds[analyzer] = model.predict(vectorizer.transform(x[cut:])).tolist()
    for k, v in preds.items():
        print(k, int(sum(y[cut:-1024] == v[:TEST])), int(sum(y[-1024:] == v[TEST:])))
    return dict(
        bank=original["digest"],
        version=sklearn.__version__,
        predictions=preds,
        labels=y[cut:].tolist(),
        sample=sha256(json.dumps([texts[-1024:], y[-1024:].tolist()]).encode()).hexdigest(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("dataset", type=Path)
    p.add_argument("record", type=Path)
    a = p.parse_args()
    data = json.dumps(run(a.bank.read_bytes(), a.dataset), separators=(",", ":")).encode()
    with a.record.open("xb") as f:
        f.write(data)
