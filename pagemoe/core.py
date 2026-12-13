"""FP32 reference operations for the Amazon Ergo checkpoint layout."""

import numpy as np


def norm(x, scale, eps=1e-12):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * scale


def relu2(x):
    return np.square(np.maximum(x, 0))


def residual(x, branch, w):
    gate = np.exp(-np.logaddexp(0, -w))
    return gate * branch + np.sqrt(1 + gate) * np.exp(-0.5 * np.logaddexp(0, w)) * x


def route(x, gate, bias, k, factor):
    scores = np.exp(-np.logaddexp(0, -(x @ gate)))
    ids = np.argsort(-(scores + bias), axis=-1, kind="stable")[..., :k]
    values = np.take_along_axis(scores, ids, axis=-1)
    return ids, values / (values.sum(axis=-1, keepdims=True) + 1e-20) * factor


def rotary(x, positions, theta):
    angle = np.outer(positions, theta ** (-np.arange(0, x.shape[-1], 2) / x.shape[-1]))
    cos, sin = np.cos(angle)[:, None].astype("f"), np.sin(angle)[:, None].astype("f")
    a, b = x[..., ::2], x[..., 1::2]
    return np.stack((a * cos - b * sin, b * cos + a * sin), axis=-1).reshape(x.shape)


def attend(qkv, q_scale, k_scale, heads, kv_heads, eps, window, theta, past=None, start=0):
    # Sharing KV heads avoids expanding long contexts to the query head count.
    n = len(qkv)
    q, k, v = np.split(qkv.reshape(n, heads + 2 * kv_heads, -1), [heads, heads + kv_heads], axis=1)
    q, k = norm(q, q_scale, eps), norm(k, k_scale, eps)
    if window:
        positions = np.arange(start, start + n)
        q, k = rotary(q, positions, theta), rotary(k, positions, theta)
    if past is not None:
        k, v = (np.concatenate((old, new)) for old, new in zip(past, (k, v)))
    out = np.empty_like(q)
    for i in range(n):
        end = len(k) - n + i + 1
        sl = slice(max(0, end - window) if window else 0, end)
        query = q[i].reshape(kv_heads, heads // kv_heads, -1)
        scores = np.einsum("hgd,thd->hgt", query, k[sl]) / np.sqrt(q.shape[-1])
        p = np.exp(scores - scores.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        out[i] = np.einsum("hgt,thd->hgd", p, v[sl]).reshape(q[i].shape)
    cache = (k[-window:].copy(), v[-window:].copy()) if window else (k, v)
    return out.reshape(n, -1), cache
