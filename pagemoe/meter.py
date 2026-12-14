"""Causal verification budget relative to greedy decoding, per request."""


class Meter:
    """Charge one unit per pass, two per position. Allow eight units of slack."""
    def __init__(self):
        self.calls = self.positions = 0
        self.previous = self.last_width = 0

    def allowance(self, n):
        # n includes the token from prefill. All counters use integer half-position units.
        if not (self.previous < n <= self.previous + self.last_width if self.previous else n == 1):
            raise ValueError("expected a contiguous committed prefix")
        available = 8 + 3*(n-1) - self.calls - 2*self.positions
        if available < 0:
            raise ValueError("verification budget exceeded")
        return min(16, available//2)

    def issue(self, n, guesses):
        if not 0 <= guesses <= self.allowance(n):
            raise ValueError("unfunded draft")
        self.previous, self.last_width = n, 1+guesses
        self.calls += 1
        self.positions += self.last_width


class Pace:
    """Slow start within a source continuation. Never propose an end marker."""
    def __init__(self, eos, start=1):
        if not 1 <= start <= 16:
            raise ValueError("invalid initial burst")
        self.eos, self.start, self.width = eos, start, start
        self.position, self.guesses = 0, 0

    def select(self, n, proposal):
        if self.guesses:
            full = n-self.position == self.guesses+1
            self.width = min(16, self.width*2) if full else self.start
        block = []
        for token in proposal[:self.width]:
            if token in self.eos:
                break
            block.append(token)
        self.position, self.guesses = n, len(block)
        return block


def audit(trace, predictions):
    """Check the issued widths at every boundary, including the final stop.

    Trace entries are (visible prefix, call number, cumulative positions, balance before).
    predictions includes prefill's first sampled ID and the terminal prediction, if any.
    """
    if type(predictions) is not int or predictions < 1:
        raise ValueError("expected a first prediction")
    positions = calls = previous = 0
    max_cost = 0
    width = 1
    for n, step, issued, credit in trace:
        if not all(type(x) is int for x in (n, step, issued, credit)):
            raise ValueError("noninteger meter event")
        if step != calls+1 or not previous < n <= previous+width:
            raise ValueError("discontinuous meter trace")
        actual = 8+3*(n-1)-calls-2*positions
        width = issued-positions
        if credit != actual or not 1 <= width <= 17 or 2*(width-1) > credit:
            raise ValueError("unfunded meter trace")
        max_cost = max(max_cost, 8-actual)
        previous, positions, calls = n, issued, step
    if not previous < predictions <= previous+width:
        raise ValueError("missing or excess terminal work")
    greedy = predictions-1
    delta = calls+2*positions-3*greedy
    if delta > 8:
        raise ValueError("terminal work exceeded allowance")
    return dict(calls=calls, positions=positions, calls_saved=greedy-calls,
                extra_positions=positions-greedy, score_delta=delta, peak_excess=max(max_cost, delta))
