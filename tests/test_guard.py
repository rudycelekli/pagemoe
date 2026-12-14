from itertools import product
import random
import unittest

from pagemoe.guard import PassGuard
from research.guarded import guarded
from research.corpus import lookup


def calls(target, width, base, other=None, extra=None):
    cap=len(target)+1
    guard = PassGuard(base,width,cap,extra) if other else None
    prefix = target[:1]
    count = positions = 0
    while len(prefix) <= len(target):
        k=min(width,cap-len(prefix))-1
        draft = guard.choose(prefix,other(prefix,k)) if guard else base(prefix,k)
        assert len(draft) <= k
        positions += 1+len(draft)
        count += 1
        for token in draft:
            if token != target[len(prefix)]:
                break
            prefix=target[:len(prefix)+1]
        if len(prefix)==len(target):
            break
        prefix=target[:len(prefix)+1]
    return count, positions


class GuardTests(unittest.TestCase):
    def test_adversarial(self):
        for n in range(1,9):
            for seq in product(range(2), repeat=n):
                target=list(seq)
                for width in (1,2,3,5,8):
                    for b in (lambda x,k:[x[-1]]*k, lambda x,k:list(reversed(x))[:k],
                              lambda x,k:[0]*(k if len(x)%2 else 0)):
                        expected=calls(target,width,b)
                        for challenger in (lambda x,k:[1]*k, lambda x,k:[1-x[-1]]*k, lambda x,k:[]):
                            for extra in (0,1,3,None):
                                steps, work = calls(target,width,b,challenger,extra)
                                self.assertLessEqual(steps,expected[0])
                                if extra is not None:
                                    self.assertLessEqual(work,expected[1]+extra)

    def test_random_early_eos(self):
        rng=random.Random(1900)
        for _ in range(500):
            source=rng.choices(range(3),k=60)
            target=source[:rng.randrange(1,61)]
            target[rng.randrange(len(target))]=7
            expected=lookup(source,target)
            for extra in (0,1,3,8,32):
                steps,work=guarded(source,target,extra=extra)
                self.assertLessEqual(steps,expected[0])
                self.assertLessEqual(work,expected[1]+extra)

    def test_residual(self):
        g=PassGuard(lambda prefix,k:[1,2,3][:k],4,40)
        self.assertEqual(g.choose([8],[9,8]),[1,2,3])
        with self.assertRaises(ValueError):
            g.choose([8],[1])
        with self.assertRaises(ValueError):
            g.choose([8,1],[2])
