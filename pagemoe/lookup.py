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


def decode(model, prompt, count, kv, first, stats):
    """The cursor always points to the last emitted token, still to be evaluated."""
    history = list(prompt)
    next_id = first
    remaining = count
    while next_id not in model.spec.eos and remaining:
        history.append(next_id)
        remaining -= 1
        yield next_id
        if not remaining:
            break
        draft = propose(history, min(model.tile, remaining)-1)
        cursor = len(history)-1
        stats["passes"] += 1
        if not draft:
            next_id = int(model.step(next_id, cursor, kv, True).argmax())
            continue
        votes = model._chunk([next_id, *draft], cursor, kv, True, greedy_rows=True)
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
