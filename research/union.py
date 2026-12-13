"""Real layer-1 masks on one fixed synthetic MXFP4 matrix. No Amazon weights."""
import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from pagemoe.pages import Pages, dense


def replay(rows):
    rng = np.random.default_rng(37)
    weights = rng.integers(0, 256, (8192, 2048), dtype="u1")
    scales = rng.integers(118, 126, (8192, 128), dtype="u1")
    pages = Pages(io.BytesIO(), weights, scales)
    groups = defaultdict(list)
    for row in rows:
        groups[row["expert"]].append(row["active"])
    results = []
    for expert, masks in groups.items():
        x = np.zeros((len(masks), 4096), "f")
        for i, mask in enumerate(masks):
            x[i, mask] = 1
        single = [pages.apply(r[None, :], native=True) for r in x]
        shared, stats = pages.apply(x, native=True)
        np.testing.assert_array_equal(shared, np.concatenate([a for a, _ in single]))
        # Integer activations and small power-of-two scales make these sums exact.
        for r, y in zip(x, shared):
            np.testing.assert_array_equal(y, dense(r[None, :], weights, scales, native=True)[0])
        active = np.flatnonzero(x.any(axis=0))
        num_scales = len(np.unique(active // 32))
        if stats["bytes"] != len(active) * 4096 + num_scales * 8192:
            raise ValueError("incorrect page accounting")
        results.append(dict(
            expert=expert, calls=len(masks), channels=len(active), groups=num_scales,
            independent_bytes=sum(stat["bytes"] for _, stat in single),
            shared_bytes=stats["bytes"],
            expanded_scale_bytes=len(active) * 8192,
            compact_scale_bytes=num_scales * 8192 + len(active) * 4,
        ))
    totals = {k: sum(r[k] for r in results) for k in results[0] if k != "expert"}
    return dict(source="docs/suite.json masks, simulated weights and unit activations",
                seed=37, totals=totals, experts=results)


if __name__ == "__main__":
    data = json.loads((Path(__file__).resolve().parents[1] / "docs/suite.json").read_text())
    print(json.dumps(replay(data["rows"]), indent=2))
