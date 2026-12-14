"""Greedy prompt lookup. Proposals are local to one request and always verified."""


def propose(history, limit):
    """Use the common continuation of the longest matching suffixes, newest first."""
    if limit < 1:
        return []
    n = len(history)
    for width in range(min(8, n-1), 1, -1):
        suffix = history[-width:]
        draft = None
        for end in range(n-1, width-1, -1):
            if history[end-1] != history[-1] or history[end-width:end] != suffix:
                continue
            following = history[end:end+limit]
            if draft is None:
                draft = following
            else:
                length = 0
                for left, right in zip(draft, following):
                    if left != right:
                        break
                    length += 1
                draft = draft[:length]
                if not draft:
                    return []
        if draft is not None:
            return draft
    return []


def repair(source, output, limit, learn=True, *, min_score=3):
    """Greedy proposal only. Mirror integrations/llama/repair.h for native decoding."""
    n = len(output)
    if n < 3 or limit < 1:
        return []
    best, cursor = 2, None
    for end in range(3, len(source)):
        errors = score = 0
        for j in range(1, min(24, n, end)+1):
            if source[end-j] == output[-j]:
                score += 1
            else:
                errors += 1
                if errors > 1:
                    break
                score -= 2
        if score > best:
            best, cursor = score, end
        elif score == best:
            cursor = None
    if cursor is None or best < min_score:
        return []
    rules = {}
    if learn:
        for i in range(max(0, n-cursor)+2, n-2):
            p = cursor-n+i
            if all(source[p+k] == output[i+k] for k in (-2, -1, 1, 2)):
                key = source[p]
                if rules.setdefault(key, output[i]) != output[i]:
                    rules[key] = key
    return [rules.get(t, t) for t in source[cursor:cursor+limit]]


def decode(model, prompt, count, kv, first, stats):
    """The cursor always points to the last emitted token, still to be evaluated."""
    history = list(prompt)
    guard = None
    mode = getattr(model, "lookup", True)
    pace = None
    if mode=="device":
        from .horizon import Horizon, native_prices
        import time
        before = time.perf_counter()
        if getattr(model,"device_tile",None)!=model.tile:
            model.device_prices,_ = native_prices(model)
            model.device_tile = model.tile
        clock = Horizon(model.device_prices,len(prompt),model.spec.eos)
        stats.update(policy=mode,prices_us=model.device_prices,device=clock.trace,
                     calibration_s=time.perf_counter()-before)
        elapsed = 0
    if mode in ("metered", "paced"):
        from .meter import Meter, Pace
        if mode == "paced":
            pace = Pace(model.spec.eos)
        meter = Meter()
    if mode == "guarded":
        from .guard import PassGuard
        guard = PassGuard(lambda prefix, k: propose(list(prompt)+prefix, k), model.tile, count, extra=8)
    next_id = first
    remaining = count
    while next_id not in model.spec.eos and remaining:
        history.append(next_id)
        remaining -= 1
        yield next_id
        if not remaining:
            break
        limit = min(model.tile, remaining)-1
        if mode=="device":
            draft = clock.advance(history,limit,elapsed)
            begin = time.perf_counter_ns()
        elif mode in ("metered", "paced"):
            n = len(history)-len(prompt)
            cap = min(limit, meter.allowance(n))
            draft = repair(prompt, history[len(prompt):], cap, min_score=8)
            if pace:
                draft = pace.select(n, draft)
            meter.issue(n, len(draft))
            stats["positions"] = meter.positions
            stats["policy"] = mode
        elif guard:
            output = history[len(prompt):]
            draft = guard.choose(output, repair(prompt, output, limit))
            stats["protected"] = guard.protected
            stats["spent"] = guard.spent
            stats["limited"] = guard.limited
            stats["positions"] = guard.paid
        elif mode in ("align", "repair"):
            draft = repair(prompt, history[len(prompt):], limit, mode == "repair")
        else:
            draft = propose(history, limit)
        cursor = len(history)-1
        stats["passes"] += 1
        if not draft:
            next_id = int(model.step(next_id, cursor, kv, True).argmax())
            if mode=="device":
                elapsed = max(1,(time.perf_counter_ns()-begin)//1000)
            continue
        votes = model._chunk([next_id, *draft], cursor, kv, True, greedy_rows=True)
        if mode=="device":
            elapsed = max(1,(time.perf_counter_ns()-begin)//1000)
        accepted = 0
        for guess, vote in zip(draft, votes):
            if guess != vote or guess in model.spec.eos:
                break
            accepted += 1
        stats["drafted"] += len(draft)
        stats["accepted"] += accepted
        stats["blocks"] += 1
        stats["rejected"] += int(accepted < len(draft))
        stats["spans"].append(dict(at=count-remaining, drafted=len(draft), accepted=accepted))
        for token in draft[:accepted]:
            history.append(token)
            remaining -= 1
            yield token
        # The first mismatch (or bonus after a full match) is the target choice.
        # Future, rejected KV slots are overwritten before becoming visible.
        next_id = int(votes[accepted])
