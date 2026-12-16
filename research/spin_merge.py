"""Independent synthetic follow-up. Recombine optimizer outputs, never hidden grades."""

import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from research.science_team import ARMS
from research.science_spin import compile_solver, solve

BASE = Path(__file__).resolve().parents[1] / "results/science-team"


def energy(s, edges):
    return -sum(w * s[i] * s[j] for i, j, w in edges)


def merge(a, b, edges):
    if len(a) != len(b) or not a or set(a + b) - {-1, 1}:
        raise ValueError("incompatible states")
    parent = list(range(len(a)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    diff = [x != y for x, y in zip(a, b)]
    for i, j, _ in edges:
        if diff[i] and diff[j]:
            parent[root(i)] = root(j)
    delta = [0] * len(a)
    for i, j, w in edges:
        if diff[i] != diff[j]:
            delta[root(i if diff[i] else j)] += 2 * w * a[i] * a[j]
    out = [b[i] if diff[i] and delta[root(i)] < 0 else x for i, x in enumerate(a)]
    if energy(out, edges) > min(energy(a, edges), energy(b, edges)):
        raise ArithmeticError("invalid offspring")
    return out


def grid(seed):
    rng = random.Random(seed)
    edges = []
    for i in range(512):
        for stride in (1, 8, 64):
            j = i + (1 if i // stride % 8 < 7 else -7) * stride
            edges.append((i, j, rng.choice((-4, -3, -2, -1, 1, 2, 3, 4))))
    return dict(L=8, N=512, edges=edges)


def run():
    policies = {a: json.loads((BASE / f"spin-{a}.json").read_bytes())["selected"] for a in ARMS}
    rows = []
    with TemporaryDirectory() as folder:
        binary = compile_solver(folder)
        start = perf_counter()
        for seed in range(1729, 1793):
            data = grid(seed)
            parents = {
                name: [solve(binary, data, choices, budget=160, seed=2 * seed + j)[2] for j in (0, 1)]
                for name, choices in policies.items()
            }
            parents["mixed"] = [parents["qwen3"][0], parents["qwen25"][1]]
            row = {}
            for name, (a, b) in parents.items():
                edges = data["edges"]
                row[name] = [energy(s, edges) for s in (a, b, merge(a, b, edges))]
            rows.append(row)
    return dict(policies=policies, seconds=perf_counter() - start, rows=rows)


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as out:
        json.dump(run(), out, separators=(",", ":"))
