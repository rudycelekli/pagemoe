"""Exact bounds on greedy target scans from partially observed acceptance.

A trace is a fixed-length, non-EOS continuation. Index 0 is the first
transition AFTER the target's prefill token. This module never predicts time.
"""
import argparse
import json
from pathlib import Path


def merge(rows):
    if not rows or not rows[0]["ids"]:
        raise ValueError("need an emitted prefix")
    ref = rows[0]
    mask = ["?"] * (len(ref["ids"])-1)
    for row in rows:
        if row["input_ids"] != ref["input_ids"] or row["ids"] != ref["ids"]:
            raise ValueError("greedy trajectory mismatch")
        meta = row.get("speculative")
        if meta is None:
            continue
        i = accepted = drafted = 0
        for span in meta["spans"]:
            k, a = span["drafted"], span["accepted"]
            if not (type(k) is int and type(a) is int and 0 <= a <= k < len(mask)-i
                    and span["at"] == len(ref["input_ids"])+i):
                raise ValueError("invalid draft trace")
            for j, mark in enumerate("+"*a + ("-" if a < k else ""), i):
                if mask[j] not in ("?", mark):
                    raise ValueError("inconsistent decisions at identical prefix")
                mask[j] = mark
            i += a+1
            accepted += a
            drafted += k
        if (i != len(mask) or accepted != meta["accepted"] or drafted != meta["drafted"]
                or len(meta["spans"]) != meta["passes"]):
            raise ValueError("incomplete draft trace")
    return "".join(mask)


def minimum(mask, depth):
    """Split after mandatory corrections. Pack each run to capacity."""
    if type(depth) is not int or depth < 0 or set(mask)-set("+-"):
        raise ValueError("expected a complete mask and nonnegative depth")
    passes = run = 0
    for sign in mask:
        run += 1
        if run == depth+1 or sign == "-":
            passes += 1
            run = 0
    return passes + int(run > 0)


def bounds(mask, depth):
    return [minimum(mask.replace("?", fill), depth) for fill in ("+", "-")]


def analyze(rows):
    page = [row for row in rows if not row["mode"].startswith("llama")]
    mask = merge(page)
    curve = {str(d): bounds(mask, d) for d in range(8)}
    lo, hi = curve["5"]
    gaps = {}
    for row in page:
        if row.get("speculative"):
            n = row["speculative"]["passes"]
            if n < hi:
                raise ValueError("trace violates scan bound at depth five")
            gaps[row["mode"]] = [n-hi, n-lo]
    return dict(mask=mask, transitions=len(mask), scans_by_max_draft=curve,
                excess_scans_at_five=gaps)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("report", type=Path)
    data = json.loads(p.parse_args().report.read_text())
    print(json.dumps({name: analyze(rows) for name, rows in data["tasks"].items()}, indent=2))
