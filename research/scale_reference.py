"""Qwen3 correctness oracle. Recompute a complete causal sequence without a KV cache."""
import numpy as np


def reference(window, spec, inputs, generated):
    """Share verified file offsets and vector data, independently unpack and score matrices."""
    if spec.arch != "qwen3" or spec.bits != 4:
        raise ValueError("requires 4-bit Qwen3 weights")
    vectors = window.vectors

    def unpack(name, start, count):
        raw = []
        for suffix in ("weight", "scales", "biases"):
            offset, rows, stride, source = window.matrices[name+"."+suffix]
            if not 0 <= start < start+count <= rows:
                raise ValueError("invalid matrix range")
            source.seek(offset+start*stride)
            chunk = source.read(count*stride)
            if len(chunk) != count*stride:
                raise ValueError("short reference read")
            if suffix == "weight":
                packed = np.frombuffer(chunk, "u1").reshape(count, -1, 32)
            else:
                bits = np.frombuffer(chunk, "<u2").astype("<u4")
                raw.append((bits << 16).view("<f4").reshape(count, -1, 1))
        w = np.empty((*packed.shape[:2], 64), "f")
        w[:, :, ::2] = packed & 15
        w[:, :, 1::2] = packed >> 4
        w *= raw[0]
        w += raw[1]
        return w.reshape(count, -1)

    def linear(x, name):
        rows = window.matrices[name+".weight"][1]
        out = np.empty((len(x), rows), "f")
        for offset in range(0, rows, 256):
            w = unpack(name, offset, min(256, rows-offset))
            out[:, offset:offset+len(w)] = x @ w.T
        return out

    def rms(x, name):
        return x * np.reciprocal(np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True)+spec.eps)) * vectors[name]

    seq = inputs+generated[:-1]
    n = len(seq)
    dim = spec.dim
    x = np.concatenate([unpack("model.embed_tokens", i, 1) for i in seq])
    phase = np.outer(np.arange(n), spec.theta ** (-np.arange(0, dim, 2)/dim))
    cs = np.cos(phase).astype("f")[:, None]
    sn = np.sin(phase).astype("f")[:, None]

    def rotate(z):
        a, b = np.split(z, 2, axis=-1)
        return np.concatenate([cs*a-sn*b, cs*b+sn*a], axis=-1)

    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    for layer in range(spec.layers):
        base = f"model.layers.{layer}."
        att = base+"self_attn."
        h = rms(x, base+"input_layernorm.weight")
        q = rotate(rms(linear(h, att+"q_proj").reshape(n, spec.heads, dim), att+"q_norm.weight"))
        k = rotate(rms(linear(h, att+"k_proj").reshape(n, spec.kv, dim), att+"k_norm.weight"))
        v = linear(h, att+"v_proj").reshape(n, spec.kv, dim)
        k, v = [np.repeat(t, spec.heads//spec.kv, axis=1).transpose(1, 0, 2) for t in (k, v)]
        scores = (q.transpose(1, 0, 2) @ k.transpose(0, 2, 1)) / np.float32(dim**0.5)
        scores[:, mask] = -np.inf
        probs = np.exp(scores - scores.max(axis=-1, keepdims=True))
        y = ((probs / probs.sum(axis=-1, keepdims=True)) @ v).transpose(1, 0, 2)
        x += linear(y.reshape(n, -1), att+"o_proj")
        h = rms(x, base+"post_attention_layernorm.weight")
        gate = linear(h, base+"mlp.gate_proj")
        with np.errstate(over="ignore"):
            silu = gate / (1 + np.exp(-gate))
        x += linear(silu * linear(h, base+"mlp.up_proj"), base+"mlp.down_proj")
    logits = linear(rms(x[len(inputs)-1:], "model.norm.weight"),
                    "model.embed_tokens" if spec.tied else "lm_head")
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite reference logits")
    return logits.argmax(axis=1).tolist()
