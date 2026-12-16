"""Standalone CPU inference for compiled four-topic word votes. Standard library only."""

import argparse
from pathlib import Path
import re
import struct

TOPICS = ("World", "Sports", "Business", "Science/Technology")
WORD = re.compile(r"[a-zA-Z]{2,24}")
MAX_BYTES = 1 << 20


def words(text):
    return list(dict.fromkeys(w.lower() for w in WORD.findall(text[:4096])[:32]))


def pack(votes):
    if not 1 <= len(votes) <= 65535:
        raise ValueError("invalid vocabulary size")
    data = bytearray(b"PMV1" + struct.pack("<H", len(votes)))
    for word, row in sorted(votes.items()):
        if not re.fullmatch("[a-z]{2,24}", word) or len(row) != 4:
            raise ValueError("invalid word or scores")
        data.extend(bytes([len(word)]) + word.encode("ascii") + struct.pack("4b", *row))
    if len(data) > MAX_BYTES:
        raise ValueError("oversized bank")
    return bytes(data)


def unpack(data):
    if not 6 <= len(data) <= MAX_BYTES or data[:4] != b"PMV1":
        raise ValueError("invalid bank")
    (count,) = struct.unpack_from("<H", data, 4)
    pos = 6
    votes = {}
    for _ in range(count):
        if pos >= len(data) or not 2 <= data[pos] <= 24 or pos + 5 + data[pos] > len(data):
            raise ValueError("invalid record")
        stop = pos + 1 + data[pos]
        word = data[pos + 1 : stop].decode("ascii")
        if word in votes or not re.fullmatch("[a-z]+", word):
            raise ValueError("invalid vocabulary")
        votes[word] = struct.unpack_from("4b", data, stop)
        pos = stop + 4
    if not count or pos != len(data):
        raise ValueError("bank length mismatch")
    return votes


def classify(votes, text):
    found = [votes[w] for w in words(text) if w in votes]
    scores = [sum(col) for col in zip(*found)] if found else [0] * 4
    best = max(scores)
    return dict(
        topic=TOPICS[scores.index(best)] if scores.count(best) == 1 else None,
        matched=len(found),
        scores=scores,
    )


if __name__ == "__main__":
    import json
    import sys

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    args = parser.parse_args()
    with args.bank.open("rb") as f:
        table = unpack(f.read(MAX_BYTES + 1))
    print(json.dumps(classify(table, sys.stdin.read(4096))))
