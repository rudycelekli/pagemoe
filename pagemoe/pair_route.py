"""Learn whether two-column verification pays off before a user stops reading."""
from .routes import PAIR_TASKS


def observe(plain, pair):
    """Relative elapsed time saved, including startup, at each possible stop."""
    count = min(plain["content_tokens"], pair["content_tokens"])
    valid = (plain["ids"] == pair["ids"] and count >= 128 and
             all(r["correct"] and r["eligible"] for r in (plain, pair)))
    def saving(a, b):
        base = plain["load_s"] * 1000 + a
        return (base - (pair["load_s"] * 1000 + b)) / base
    finish = saving(plain["total_ms"], pair["total_ms"])
    margins = [saving(a, b) for a, b in zip(plain["token_ms"][127:count], pair["token_ms"][127:count])]
    # Post-study sensitivity. A pair-only setup cost d and shared cost c
    # retain the 5% margin iff d + .05*c <= min(.95*plain - pair).
    def slack(a, b):
        return .95 * (plain["load_s"] * 1000 + a) - (pair["load_s"] * 1000 + b)
    budget = min([slack(plain["total_ms"], pair["total_ms"])] + [
        slack(a, b) for a, b in zip(plain["token_ms"][127:count], pair["token_ms"][127:count])])
    worst = min(margins, default=None)
    draft = pair["server"]
    return dict(valid=valid, finish=finish, worst=worst, budget_ms=budget if valid else None,
                position=128+margins.index(worst) if margins else None,
                acceptance=draft.get("draft_n_accepted", 0)/draft["draft_n"])


def select(first):
    """No second-order information is available here."""
    return dict(acceptance=first["valid"] and first["acceptance"] >= .5,
                finish=first["valid"] and first["finish"] >= .05,
                prefix=first["valid"] and min(first["finish"], first["worst"]) >= .05)


def replay(rows):
    by = {(r["mode"], r["repeat"]): r for r in rows}
    if (len(by) != len(rows) or len({(r["size"], r["task"]) for r in rows}) != 1
            or rows[0]["task"] not in PAIR_TASKS):
        raise ValueError("mixed or duplicate trials")
    first = observe(by["plain", 0], by["pair", 0])
    decisions = select(first)
    second = observe(by["plain", 1], by["pair", 1])
    plain = by["plain", 1]
    results = {}
    for name, use in decisions.items():
        r = by["pair", 1] if use else plain
        results[name] = dict(mode=r["mode"], valid=second["valid"] if use else plain["eligible"] and plain["correct"],
                             saved_ms=plain["total_ms"]-r["total_ms"]+1000*(plain["load_s"]-r["load_s"]),
                             worst=second["worst"] if use else (0. if plain["content_tokens"] >= 128 else None))
    promote = (decisions["prefix"] and select(second)["prefix"]
               and plain["ids"] == by["plain", 0]["ids"])
    margin = min(first["worst"], first["finish"], second["worst"], second["finish"]) if promote else 0.
    return dict(first=first, second=second, results=results,
                route=dict(mode="pair" if promote else "plain", margin=margin))


def charge_verification(transfer, shared_ms, extra_ms):
    """Local deployment check only. Keep replay and its preregistered rule intact."""
    import math
    if not all(math.isfinite(t) and t >= 0 for t in (shared_ms, extra_ms)):
        raise ValueError("invalid verification duration")
    if transfer["route"]["mode"] == "pair":
        budget = min(transfer[o]["budget_ms"] for o in ("first", "second"))
        if extra_ms + .05*shared_ms > budget:
            return dict(mode="plain", margin=0.)
    return transfer["route"]
