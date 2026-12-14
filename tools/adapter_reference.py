"""Compare native greedy decisions with eager Transformers on the same 4/8-bit data.

Run PYTHONPATH=. python tools/adapter_reference.py --fetch smol
A fresh FP32 matrix is materialized for each Linear or Embedding and then released.
"""
import argparse
import json
import urllib.request

import numpy as np
import torch
import transformers as hf

from pagemoe.adapters import MODELS
from pagemoe.qwen import Decoder


def reference(m):
    spec = m.spec
    with urllib.request.urlopen(spec.base + "config.json", timeout=60) as f:
        config = json.load(f)
    config.pop("quantization_config", None)
    config.pop("quantization", None)
    architecture = config.pop("model_type")
    cfg = hf.AutoConfig.for_model(architecture, **config)
    cfg._attn_implementation = "eager"
    model_type = {"llama": hf.LlamaForCausalLM, "qwen2": hf.Qwen2ForCausalLM,
                  "qwen3": hf.Qwen3ForCausalLM}[architecture]
    with torch.device("meta"):
        ref = model_type(cfg).eval()
    ref.model.rotary_emb = type(ref.model.rotary_emb)(cfg)
    for name, module in ref.named_modules():
        for key, param in list(module.named_parameters(recurse=False)):
            if param.ndim == 1:
                setattr(module, key, torch.nn.Parameter(torch.tensor(m.w[name + "." + key])))
        if not isinstance(module, (torch.nn.Linear, torch.nn.Embedding)):
            continue
        matrix = "model.embed_tokens" if spec.tied and name == "lm_head" else name
        packed, scales, biases = m.tensors(matrix)

        def load(layer, inputs, data=(packed, scales, biases)):
            p, s, b = data
            weight = torch.empty(layer.weight.shape, dtype=torch.float32)
            for start in range(0, len(p), 1024):
                sl = slice(start, start + 1024)
                words = torch.tensor(p[sl].view("<u4").astype("int64"))
                codes = (words[..., None] >> torch.arange(0, 32, spec.bits)) & (2**spec.bits - 1)
                q = codes.float().reshape(len(words), -1, 64)

                def unpack(t):
                    dtype = torch.float16 if m.fp16 else torch.bfloat16
                    return torch.tensor(t[sl].view("int16")).view(dtype).float()[..., None]

                weight[sl].copy_((q * unpack(s) + unpack(b)).flatten(1))
            layer.weight = torch.nn.Parameter(weight, requires_grad=False)

        def release(layer, inputs, outputs):
            layer.weight = torch.nn.Parameter(torch.empty_like(layer.weight, device="meta"))

        module.register_forward_pre_hook(load)
        module.register_forward_hook(release)
    return ref


@torch.no_grad()
def check(m):
    torch.set_num_threads(4)
    ref = reference(m)
    rows = []
    for prompt in ["What is the capital of France? Answer in one word.", "Write a Python function to add two numbers."]:
        ids = m.ids(prompt)
        n = len(ids)
        kv = m.allocate(n + 6)
        outputs = []
        for pos in range(n + 5):
            logits = m.step(ids[pos], pos, kv, pos >= n - 1)
            if logits is not None:
                outputs.append(logits)
                token = int(logits.argmax())
                ids.append(token)
                if token in m.spec.eos:
                    break
        # One causal forward pass scores the entire generated path.
        scores = ref(torch.tensor([ids[:-1]]), use_cache=False).logits[0, n - 1:].float().numpy()
        err = float(np.max(np.abs(np.stack(outputs) - scores)))
        if scores.argmax(-1).tolist() != ids[n:] or not err < 0.05:
            raise ValueError((scores.argmax(-1).tolist(), ids[n:], err))
        rows.append(dict(prompt=prompt, input_ids=ids[:n], tokens=ids[n:], max_logit_error=err))
    return dict(model=m.spec.name, revision=m.spec.revision, torch=torch.__version__,
                transformers=hf.__version__, results=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    p.add_argument("--fetch", required=True, action="store_true")
    p.add_argument("--directory", help="reuse verified local weights, fetch only pinned model config")
    args = p.parse_args()
    print(json.dumps(check(Decoder(args.directory, spec=MODELS[args.model])), indent=2))
