"""Independent, optional PyTorch/Transformers comparison against local tiny weights."""

import json
import sys

import numpy as np

from .engine import Ergo


def compare(root):
    import torch
    import transformers

    torch.set_num_threads(1)
    ref = transformers.AutoModelForCausalLM.from_pretrained(
        root,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.float32,
        attn_implementation="eager",
        experts_implementation="eager",
    ).eval()
    ours = Ergo(root)
    rows = []
    for prompt in [[2, 42, 123], [2, 41, 82, 12, 975, 22, 5, 101, 72], [2]]:
        ours.reset()
        ids = list(prompt)
        errors = []
        with torch.inference_mode():
            for step in range(6):
                expected = ref(torch.tensor([ids]), use_cache=False).logits[0, -1].numpy()
                actual = ours.forward(ids if step == 0 else ids[-1:])
                np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=0)
                if expected.argmax() != actual.argmax():
                    raise AssertionError("greedy token mismatch")
                errors.append(float(np.max(np.abs(expected - actual))))
                ids.append(int(actual.argmax()))
        rows.append(dict(prompt=prompt, generated=ids[len(prompt) :], max_abs_error=max(errors)))
    return dict(
        torch=torch.__version__,
        transformers=transformers.__version__,
        numpy=np.__version__,
        vocab=ours.c["vocab_size"],
        results=rows,
    )


if __name__ == "__main__":
    print(json.dumps(compare(sys.argv[1]), indent=2))
