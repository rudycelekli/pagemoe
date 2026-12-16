from itertools import product
from unittest import TestCase

from research.spin_merge import energy, merge


class Recombine(TestCase):
    def test_all_parent_pairs_on_signed_chain(self):
        edges = [(0, 1, -4), (1, 2, 2), (2, 3, -3), (3, 4, 1)]
        states = list(product((-1, 1), repeat=5))
        for a, b in product(states, repeat=2):
            child = merge(a, b, edges)

            def valid(s):
                return all(z in (x, y) for z, x, y in zip(s, a, b)) and all(
                    (s[i] == a[i]) == (s[j] == a[j])
                    for i, j, _ in edges
                    if a[i] != b[i] and a[j] != b[j]
                )

            self.assertTrue(valid(child))
            self.assertEqual(energy(child, edges), min(energy(s, edges) for s in states if valid(s)))


class Repair(TestCase):
    def test_exact_star_minimum(self):
        from research.spin_repair import star, pack

        a = [1, -1, 1, -1, 1, 1, -1, 1]
        b = [-v for v in a]
        self.assertEqual(pack(a, b), bytes(1))
        b[3] *= -1
        self.assertEqual(pack(a, b), bytes([8]))
        edges = [(0, i, 3 - i) for i in range(1, 7)] + [(i, 7, i - 2) for i in range(1, 7)]
        neighbors = [[] for _ in a]
        for i, j, w in edges:
            neighbors[i].append((j, w))
            neighbors[j].append((i, w))
        star(a, neighbors, 0)
        self.assertEqual(a[-1], 1)
        self.assertEqual(
            energy(a, edges), min(energy(s + (1,), edges) for s in product((-1, 1), repeat=7))
        )
