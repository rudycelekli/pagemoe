"""Spend completed virtual calls, never predicted future acceptance."""


class PassGuard:
    """One immutable source, one deterministic baseline and one greedy transcript.

    Each call to choose must precede exactly one verification. History includes
    the first token from prefill and all target corrections, without the prompt.
    The baseline takes (committed output prefix, maximum guesses) and returns
    a deterministic list of IDs. It must not consult the challenger.
    """
    def __init__(self, baseline, width, count, extra=None):
        if width < 1 or count < 1:
            raise ValueError("positive width and horizon required")
        if extra is not None and (type(extra) is not int or extra < 0):
            raise ValueError("extra positions must be a nonnegative integer")
        self.extra = extra
        self.paid = self.completed_positions = self.limited = 0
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
            self.completed_positions += 1+len(self.block)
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
        if self.extra is not None:
            # Credit only the matched part of an unfinished virtual block.
            # The shared prefix plus one more position is guaranteed progress.
            budget = self.completed_positions+matched+self.extra-self.paid
            if budget < 0:
                raise ValueError("virtual position budget exceeded")
            shared = 0
            for left, right in zip(new, residual):
                if left != right:
                    break
                shared += 1
            if len(new) > shared+budget:
                self.limited += 1
                new = new[:shared+budget] if budget else residual
        self.paid += 1+len(new)
        self.actual += 1
        return new
