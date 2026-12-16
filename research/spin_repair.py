"""Transfer a 512-bit repair map between two independent searches."""

import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from research.spin_merge import grid, energy, BASE
from research.science_spin import compile_solver, solve


def pack(a, b):
    if len(a) != len(b) or not a or set(a + b) - {-1, 1}:
        raise ValueError("incompatible spins")
    invert = sum(x != y for x, y in zip(a, b)) > len(a) // 2
    return sum(1 << i for i, (x, y) in enumerate(zip(a, b)) if (x != y) != invert).to_bytes(
        (len(a) + 7) // 8, "little"
    )


def star(s, adj, i):
    # The six neighbors of a cubic grid point form an independent set.
    leaves = adj[i]
    h = [sum(w * s[k] for k, w in adj[j] if k != i) for j, _ in leaves]

    def choice(x):
        fields = [v + x * w for v, (_, w) in zip(h, leaves)]
        return (
            sum(map(abs, fields)),
            x,
            [1 if v > 0 else -1 if v < 0 else s[j] for v, (j, _) in zip(fields, leaves)],
        )

    current = sum(s[j] * (v + s[i] * w) for v, (j, w) in zip(h, leaves))
    best, x, values = max(choice(-1), choice(1))
    if best > current:
        s[i] = x
        for (j, _), value in zip(leaves, values):
            s[j] = value


def check(data, a, b, seed):
    edges = data["edges"]
    adj = [[] for _ in a]
    for i, j, w in edges:
        adj[i].append((j, w))
        adj[j].append((i, w))
    rng = random.Random(seed + 30000)
    order = list(range(len(a)))
    rng.shuffle(order)
    message = pack(a, b)
    mask = [(message[j // 8] >> (j % 8)) & 1 for j in range(len(a))]
    shuffled = mask.copy()
    rng.shuffle(shuffled)

    def attempt(order):
        s = a.copy()
        for i in order[:64]:
            star(s, adj, i)
        return energy(s, edges)

    def stability(i):
        return a[i] * sum(a[j] * w for j, w in adj[i])

    return dict(
        parent=energy(a, edges),
        guided=attempt(sorted(order, key=lambda j: -mask[j])),
        shuffled=attempt(sorted(order, key=lambda j: -shuffled[j])),
        uniform=attempt(order),
        weak=attempt(sorted(order, key=stability)),
        different=sum(mask),
    )


def run():
    policies = json.loads((BASE / "merge.json").read_bytes())["policies"]
    rows = []
    with TemporaryDirectory() as folder:
        binary = compile_solver(folder)
        start = perf_counter()
        for seed in range(1793, 1857):
            data = grid(seed)
            parents = {
                name: [solve(binary, data, choices, budget=160, seed=2 * seed + j)[2] for j in (0, 1)]
                for name, choices in policies.items()
            }
            parents["mixed"] = [parents["qwen3"][0], parents["qwen25"][1]]
            rows.append(
                {
                    name: check(data, *sorted(pair, key=lambda x: energy(x, data["edges"])), seed)
                    for name, pair in parents.items()
                }
            )
    return dict(policies=policies, seconds=perf_counter() - start, rows=rows)


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as out:
        json.dump(run(), out, separators=(",", ":"))
