"""Spend completed virtual calls, never predicted future acceptance."""


class PassGuard:
    """One immutable source, one deterministic baseline and one greedy transcript.

    Each call to choose must precede exactly one verification. History includes
    the first token from prefill and all target corrections, without the prompt.
    The baseline takes (committed output prefix, maximum guesses) and returns
    a deterministic list of IDs. It must not consult the challenger.
    """
    def __init__(self, baseline, width, count):
        if width < 1 or count < 1:
            raise ValueError("positive width and horizon required")
        self.baseline = baseline
        self.width = width
        self.count = count
        self.start = 1
        self.virtual = self.actual = self.protected = self.spent = self.previous = 0
        self.block = None

    def cap(self, pos):
        return min(self.width, self.count-pos)-1

    def choose(self, output, proposal):
        n = len(output)
        if not self.previous < n < self.count or (not self.previous and n != 1):
            raise ValueError("one call per verified prefix, starting at prefill")
        self.previous = n
        while True:
            if self.block is None:
                k = self.cap(self.start)
                self.block = list(self.baseline(output[:self.start], k))[:k]
            # A virtual pass completes on its first mismatch or bonus token.
            available = n-self.start
            matched = 0
            for token in self.block:
                if matched == available or output[self.start+matched] != token:
                    break
                matched += 1
            if available == matched:
                break
            self.virtual += 1
            self.start += matched+1
            self.block = None
        if self.actual > self.virtual:
            raise ValueError("verification did not preserve the virtual prefix")
        residual = self.block[matched:]
        new = list(proposal)[:self.cap(n)]
        if not new:
            new = residual
        elif new[:len(residual)] != residual:
            if self.actual == self.virtual:
                self.protected += 1
                new = residual
            else:
                self.spent += 1
        self.actual += 1
        return new
