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


def decode(target, prompt, count, kv, first, stats):
    draft = target.draft
    history = list(prompt)
    token = first
    draft_kv = None
    synced = 0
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
        guesses = []
        stop = min(cap, left-1)
        cost = target.scan_cost
        cache = target.window.residency if target.window else None
        marginal = cost.marginal(cache.used if cache else 0) if cost else 0
        if stop > 0:
            then = time.perf_counter()
            if draft_kv is None:
                draft_kv = draft.allocate(len(prompt)+count)
            survival, expected = 1., 1.
            while len(guesses) < stop:
                context = history + guesses
                while synced < len(context):
                    chunk = context[synced:synced+draft.tile]
                    logits = draft._chunk(chunk, synced, draft_kv, synced+len(chunk)==len(context))
                    synced += len(chunk)
                guess = int(logits.argmax())
                if guess in draft.spec.eos:
                    break
                if cost:
                    p = float(1 / np.exp(logits-logits[guess]).sum())
                    if not worthwhile(p, survival, expected, len(guesses), marginal):
                        stats["cutoffs"] += 1
                        break
                    survival *= p
                    expected += survival
                guesses.append(guess)
            stats["draft_s"] += time.perf_counter()-then
        votes = target._chunk([token, *guesses], start, kv, True, greedy_rows=True)
        accepted = 0
        for guess, vote in zip(guesses, votes):
            if guess != vote:
                break
            accepted += 1
        synced = min(synced, len(history)+accepted)
        stats["passes"] += 1
        stats["drafted"] += len(guesses)
        stats["accepted"] += accepted
        stats["spans"].append(dict(at=start, drafted=len(guesses), accepted=accepted,
                                   marginal=marginal))
        for verified in guesses[:accepted]:
            history.append(verified)
            yield verified
        token = int(votes[accepted])
