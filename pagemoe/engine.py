"""Single-sequence, incremental Ergo CPU inference with an optional MXFP4 page cache."""

import numpy as np

from .core import attend, norm, relu2, residual, route
from .pages import PageCache, dense
from .storage import Weights


class Ergo:
    def __init__(self, root, page_mib=0):
        self.weights = Weights(root)
        c = self.weights.config
        if (
            c["model_type"] != "ergo"
            or c.get("moe_latent_size", 0)
            or c.get("global_attention_scale") is not None
            or c.get("moe_routing_method") != "sigmoid_topk"
            or not c["moe_expert_output_rms_norm"]
            or c["num_attention_heads"] * c["head_dim"] != c["hidden_size"]
            or c["num_attention_heads"] % c["num_key_value_heads"]
            or c.get("quantization_config", {}).get("quant_method") not in (None, "mxfp4")
        ):
            raise ValueError("unsupported Ergo configuration")
        self.c = c
        self.mx = c.get("quantization_config", {}).get("quant_method") == "mxfp4"
        self.pages = PageCache(page_mib * (1 << 20))
        self.eps = c["rms_norm_eps"]
        self.reset()

    def reset(self):
        self.past = {}
        self.position = 0

    def moe(self, x, layer, get):
        c = self.c
        ids, prob = route(
            x,
            get("gate_kernel"),
            get("router_bias"),
            c["num_experts_per_tok"],
            c["moe_routed_scaling_factor"],
        )
        shared = relu2(x @ get("shared_up_proj")) @ get("shared_down_proj")
        out = norm(shared, get("shared_expert_output_norm.scale"), self.eps)
        for expert in np.unique(ids):
            rows, slots = np.nonzero(ids == expert)
            if self.mx:

                def pair(name):
                    return get(name, expert), get(name + "_scale", expert)

                h = relu2(dense(x[rows], *pair("up_proj")))
                y = self.pages.down((layer, int(expert)), h, lambda: pair("down_proj"))
            else:
                h = relu2(x[rows] @ get("up_proj", expert))
                y = h @ get("down_proj", expert)
            y = norm(y, get("expert_output_norm.scale", expert), self.eps)
            out[rows] += y * prob[rows, slots, None]
        return out

    def forward(self, ids):
        """Consume a chunk and return last-position logits. Call reset between sequences."""
        c = self.c
        if not len(ids) or self.position + len(ids) > c["max_position_embeddings"]:
            raise ValueError("empty input or context limit exceeded")
        get = self.weights.get
        x = np.stack([get("tok_embeddings.weight", int(i)) for i in ids])
        next_cache = {}
        for i in range(c["num_hidden_layers"]):

            def layer(name):
                return get(f"layers.{i}." + name)

            def ffn(name, *args):
                return get(f"layers.{i}.feed_forward." + name, *args)

            window = c.get("sliding_window", c.get("local_attention_window"))
            if (i + 1) % c["global_attention_every_n_layers"] == 0:
                window = None
            theta = c.get("rope_theta") or c["rope_parameters"]["sliding_attention"]["rope_theta"]
            h = norm(x, layer("attention_norm.weight"), self.eps)
            qkv = h @ layer("attention.wqkv.weight").T
            a, next_cache[i] = attend(
                qkv,
                layer("attention.q_norm.weight"),
                layer("attention.k_norm.weight"),
                c["num_attention_heads"],
                c["num_key_value_heads"],
                self.eps,
                window,
                theta,
                self.past.get(i),
                self.position,
            )
            branch = a @ layer("attention.wo.weight").T
            x = residual(
                x,
                norm(branch, layer("post_attention_norm.weight"), self.eps),
                layer("post_attention_residual.scale"),
            )
            h = norm(x, layer("ffn_norm.weight"), self.eps)
            if i < c["num_dense_blocks"]:
                branch = relu2(h @ ffn("up.weight").T) @ ffn("down.weight").T
            else:
                branch = self.moe(h, i, ffn)
            x = residual(
                x,
                norm(branch, layer("post_ffn_norm.weight"), self.eps),
                layer("post_ffn_residual.scale"),
            )
        last = norm(x[-1:], get("norm.weight"), self.eps)
        # A full Ergo output matrix alone has 2^31 entries.
        logits = np.empty(c["vocab_size"], "f")
        for start in range(0, len(logits), 4096):
            n = min(4096, len(logits) - start)
            logits[start : start + n] = get("output.weight", start, n).reshape(n, -1) @ last[0]
        if not np.isfinite(logits).all():
            raise ArithmeticError("nonfinite logits")
        self.position += len(ids)
        self.past = next_cache
        return logits

    def generate(self, ids, tokens):
        self.reset()
        for _ in range(tokens):
            token = int(self.forward(ids).argmax())
            yield token
            if token == self.c["eos_token_id"]:
                return
            ids = [token]
