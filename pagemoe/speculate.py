"""Greedy verification with a request-local draft cursor and online cost probes."""
import time
import numpy as np


class ScanCost:
    """Estimate seconds per byte from sampled, already-needed target blocks."""
    def __init__(self):
        self.samples = self.sample_bytes = self.blocks = 0
        self.io = self.one = self.extra = self.probe_seconds = 0.0
        self.read_bytes = self.total_bytes = 0

    def sample(self, size):
        self.blocks += 1
        self.total_bytes += size
        return (self.blocks-1) % 64 == 0

    def record(self, size, read, single, wide, width):
        self.samples += 1
        self.sample_bytes += size
        if read:
            self.read_bytes += size
        self.io += read
        self.one += single
        self.extra += max(0, wide-single)/(width-1)
        self.probe_seconds += single + wide

    def marginal(self, resident):
        # Estimate the cost of another verified position relative to a
        # one-token scan, accounting for blocks retained for the NEXT pass.
        miss = 1 - min(1, resident / max(1, self.total_bytes))
        base = self.one + miss*self.io*self.sample_bytes/max(1, self.read_bytes)
        return self.extra/base if base else 0.15

    def stats(self):
        return dict(samples=self.samples, sample_bytes=self.sample_bytes,
                    read_s=self.io, single_s=self.one, extra_s=self.extra,
                    probe_s=self.probe_seconds, scan_bytes=self.total_bytes)


def worthwhile(probability, survival, expected, depth, marginal):
    """Does including the next proposal lower expected seconds per emitted ID?"""
    gain = survival*probability
    return gain*(1 + depth*marginal) > expected*marginal


class Cursor:
    """A draft KV prefix. Never retain an unverified proposal across passes."""
    def __init__(self, draft, length):
        self.draft = draft
        self.length = length
        self.kv = None
        self.synced = 0

    def propose(self, history, stop, marginal, stats):
        guesses = []
        if stop <= 0:
            return guesses
        then = time.perf_counter()
        if self.kv is None:
            self.kv = self.draft.allocate(self.length)
        survival, expected = 1., 1.
        while len(guesses) < stop:
            context = history + guesses
            while self.synced < len(context):
                chunk = context[self.synced:self.synced+self.draft.tile]
                logits = self.draft._chunk(chunk, self.synced, self.kv,
                                           self.synced+len(chunk)==len(context))
                self.synced += len(chunk)
            guess = int(logits.argmax())
            if guess in self.draft.spec.eos:
                break
            if marginal is not None:
                p = float(1 / np.exp(logits-logits[guess]).sum())
                if not worthwhile(p, survival, expected, len(guesses), marginal):
                    stats["cutoffs"] += 1
                    break
                survival *= p
                expected += survival
            guesses.append(guess)
        stats["draft_s"] += time.perf_counter()-then
        return guesses

    def verify(self, history, guesses, votes):
        accepted = 0
        for guess, vote in zip(guesses, votes):
            if guess != vote:
                break
            accepted += 1
        self.synced = min(self.synced, len(history)+accepted)
        return accepted, int(votes[accepted])


def begin_stats():
    return dict(passes=0, drafted=0, accepted=0, cutoffs=0, draft_s=0., spans=[], probes=None)


def fuse(target, prompt, count, kv, start, chunk, cap):
    """Fit guesses inside the existing final eight-position kernel group."""
    stats = target.spec_stats = begin_stats()
    cursor = Cursor(target.draft, len(prompt)+count)
    guesses = cursor.propose(prompt, cap, None, stats)
    try:
        votes = target._chunk(list(chunk)+guesses, start, kv, True,
                              greedy_rows=True, tail=len(guesses)+1)
    finally:
        target.pricing = False
    if target.scan_cost:
        stats["probes"] = target.scan_cost.stats()
    accepted, bonus = cursor.verify(prompt, guesses, votes)
    stats["prefill"] = dict(positions=len(chunk), drafted=len(guesses), accepted=accepted)
    yield from guesses[:accepted]
    yield from decode(target, list(prompt)+guesses[:accepted], count-accepted, kv,
                      bonus, stats, cursor=cursor)


def decode(target, prompt, count, kv, first, stats, *, cursor=None):
    history = list(prompt)
    token = first
    cursor = cursor or Cursor(target.draft, len(prompt)+count)
    cap = min(target.draft_tokens, target.tile-1)
    # Reuse only validated draft KV. Target KV beyond the committed cursor
    # may also contain rejected guesses and is overwritten causally.
    while token not in target.spec.eos and len(history)-len(prompt) < count:
        history.append(token)
        yield token
        left = count - (len(history)-len(prompt))
        if left == 0:
            break
        start = len(history)-1
        stop = min(cap, left-1)
        cost = target.scan_cost
        cache = target.window.residency if target.window else None
        marginal = cost.marginal(cache.used if cache else 0) if cost else 0
        guesses = cursor.propose(history, stop, marginal if cost else None, stats)
        votes = target._chunk([token, *guesses], start, kv, True, greedy_rows=True)
        accepted, token = cursor.verify(history, guesses, votes)
        stats["passes"] += 1
        stats["drafted"] += len(guesses)
        stats["accepted"] += accepted
        stats["spans"].append(dict(at=start, drafted=len(guesses), accepted=accepted,
                                   marginal=marginal))
        for verified in guesses[:accepted]:
            history.append(verified)
            yield verified
