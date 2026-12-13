import hashlib
import json
import re
import urllib.request
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[1]
worker = (root / "docs/model.js").read_text()
from tokenizers import Tokenizer
from torch.nn import functional as F

torch.set_num_threads(2)
b = urllib.request.urlopen(
    "https://huggingface.co/AntonKorznikov/SparseTransformer/resolve/8aa3b870354f1decc3c533466978aeaaf8471f42/main_mlp_mult_8_K_8/ckpt_iter300000.pt",
    timeout=120,
).read()
assert (
    hashlib.sha256(b).hexdigest()
    == "7a909616ba8dd4dbc6827bb88fedf1f298e6da3edd3f1672ddcf49ae58d9f0d3"
)
w = [
    torch.frombuffer(bytearray(b[o : o + n * 4]), dtype=torch.float32)
    for o, n in json.loads(re.search(r"const offsets = (.*);", worker).group(1))
]


def norm(x, v):
    return F.rms_norm(x, (256,), v, 1e-6)


def rotate(x):
    a = torch.outer(torch.arange(len(x)), 10000 ** (-torch.arange(0, 32, 2) / 32))[:, None, :]
    a = a.repeat(1, 1, 2)
    u, v = x.chunk(2, -1)
    return (x * a.cos() + torch.cat((-v, u), -1) * a.sin()).transpose(0, 1)


def linear(x, i):
    return F.linear(x, w[i].view(-1, x.size(-1)), w[i + 1])


def next_token(tokens):
    x = w[0].view(-1, 256)[tokens]
    active = []
    for i in range(1, 51, 10):
        q, k, v = linear(norm(x, w[i]), i + 1).view(len(tokens), 3, 8, 32).unbind(1)
        x = x + linear(
            F.scaled_dot_product_attention(rotate(q), rotate(k), v.transpose(0, 1), is_causal=True)
            .transpose(0, 1)
            .reshape(-1, 256),
            i + 3,
        )
        z = linear(norm(x, w[i + 5]), i + 6).relu()
        val, idx = z.topk(8)
        active.append(sorted(idx[-1][val[-1] > 0].tolist()))
        x = x + linear(torch.zeros_like(z).scatter_(1, idx, val), i + 8)
    return int(F.linear(norm(x[-1], w[51]), w[52].view(-1, 256)).argmax()), active


tokenizer = urllib.request.urlopen(
    "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json"
).read()
assert (
    hashlib.sha256(tokenizer).hexdigest()
    == "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6"
)
t = Tokenizer.from_str(tokenizer.decode())
rows = []
for prompt in [
    "Once upon a time, there was a little robot who",
    "The cat looked inside the box and",
    "One day, Lily found a magic key.",
    "Why is the sky blue?",
]:
    ids = t.encode(prompt).ids
    generated = []
    sets = []
    for _ in range(28):
        tok, a = next_token(ids + generated)
        sets.append(a)
        generated.append(tok)
        if tok == 50256:
            break
    print(prompt, t.decode(generated))
    rows.append(dict(prompt=prompt, input=ids, output=generated, first=sets[0]))
(root / "results/story.json").write_text(json.dumps(rows, indent=1) + "\n")
