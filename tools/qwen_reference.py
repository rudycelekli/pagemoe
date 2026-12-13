"""Cross-check a native quantized decoder with a fully expanded HF model (~4 GB RAM)."""

import json
import time

import numpy as np
import torch
import transformers

from pagemoe.qwen import Qwen

torch.set_num_threads(4)
m = Qwen()
cfg = transformers.Qwen3Config(
    vocab_size=151936,
    hidden_size=1024,
    head_dim=128,
    intermediate_size=3072,
    num_hidden_layers=28,
    num_attention_heads=16,
    num_key_value_heads=8,
    max_position_embeddings=40960,
    rms_norm_eps=1e-6,
    rope_theta=1000000.0,
    tie_word_embeddings=True,
    attention_bias=False,
    hidden_act="silu",
    attn_implementation="eager",
)
ref = transformers.Qwen3ForCausalLM(cfg).eval()
results = []
with torch.no_grad():
    for name, param in ref.named_parameters():
        if param.ndim == 1:
            param.copy_(torch.from_numpy(m.w[name]))
        else:
            codes, scales, biases = m.tensors(name.removesuffix(".weight"))
            for start in range(0, len(codes), 512):
                sl = slice(start, start + 512)
                # Separate implementation, extracting eight nibbles from each 32-bit word.
                words = torch.tensor(codes[sl].view("<u4").astype("int64"))
                q = (
                    ((words[..., None] >> torch.arange(0, 32, 4)) & 15)
                    .float()
                    .reshape(len(words), -1, 64)
                )

                def bf16(t):
                    return torch.tensor(t[sl].view("int16")).view(torch.bfloat16).float()[..., None]

                param[sl].copy_((q * bf16(scales) + bf16(biases)).flatten(1))
    for prompt in [
        "What is the capital of France? Answer in one word.",
        "Write a Python function to add two numbers.",
        "What is 7 plus 5?",
    ]:
        ids = m.ids(prompt)
        kv = np.empty((28, 2, len(ids) + 10, 8, 128), "f")
        gen = []
        errors = []
        t = time.perf_counter()
        for pos in range(len(ids) + 9):
            actual = m.step(ids[pos], pos, kv, pos >= len(ids) - 1)
            if actual is None:
                continue
            logits = ref(torch.tensor([ids]), use_cache=False).logits[0, -1].numpy()
            err = float(np.max(np.abs(actual - logits)))
            errors.append(err)
            tok = int(actual.argmax())
            if tok != logits.argmax() or not err < 0.05:
                raise ValueError((pos, tok, logits.argmax(), err))
            gen.append(tok)
            if tok in [151643, 151645]:
                break
            ids.append(tok)
        results.append(
            dict(
                prompt=prompt,
                tokens=gen,
                text=m.tokenizer.decode(gen, skip_special_tokens=True),
                max_logit_error=max(errors),
            )
        )
print(
    json.dumps(
        dict(torch=torch.__version__, transformers=transformers.__version__, results=results),
        indent=2,
    )
)
