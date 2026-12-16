"""Post-hoc precision audit of stored score pairs. Answers are used only after decoding."""

import json
from pathlib import Path
import numpy as np
from pagemoe.advice import encode, request, refine, resolve
from research.science_advice import PRIOR, center


def audit(data):
    old = json.loads(PRIOR.read_bytes())["decisions"]
    sizes = dict(base=0, request=0, detail=0, full=0)
    counts = dict(requested=0, changed=0, correct=0, equal=0, halfEqual=0, singleEqual=0)
    for row in data["rows"]:
        a, b = [center(c["scores"], old, row["category"], i) for i, c in enumerate(row["calls"])]
        msg = encode(b)
        if msg.hex() != row["advice"]:
            raise ValueError("different first message")
        mask = request(a, msg)
        extra = refine(b, mask)
        final = resolve(a, msg, extra)
        sizes["base"] += len(msg)
        sizes["request"] += len(mask)
        sizes["detail"] += len(extra)
        sizes["full"] += b.nbytes
        counts["requested"] += bool(extra)
        counts["changed"] += final != row["pred"]["relay"]
        counts["equal"] += int(final == int(np.argmax(a + b)))
        counts["halfEqual"] += int(np.argmax(a + b.astype("<f2")) == np.argmax(a + b))
        counts["singleEqual"] += int(np.argmax(a + b.astype("<f4")) == np.argmax(a + b))
        counts["correct"] += final == row["answer"]
    return dict(**sizes, **counts, total=sizes["base"] + sizes["request"] + sizes["detail"])


if __name__ == "__main__":
    print(
        json.dumps(
            audit(
                json.loads(
                    (
                        Path(__file__).resolve().parents[1] / "results/science-team/advice.json"
                    ).read_bytes()
                )
            )
        )
    )
