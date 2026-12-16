"""Incremental and batched Ergo CPU inference with an optional MXFP4 page cache."""

import numpy as np

from .common import CommonWeights
from .demand import DemandPool
from .core import attend, norm, relu2, residual, route
from .pages import ExpertMaps, PageCache, dense, direct
from .storage import Weights


class Ergo:
    def __init__(self, root, page_mib=0, native=False, *, direct_mx=False, map_mib=0,
                 common_mib=0, common_raw=False, shared_reads=None, mapped_pages=False,
                 ordered_down=False, demand_mib=0):
        self.weights = root if isinstance(root, Weights) else Weights(root)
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
        self.common = None
        if common_mib or shared_reads is not None or common_raw:
            if not hasattr(self.weights, "root") or (common_raw and not common_mib):
                raise ValueError("common cache requires local weights and a budget for raw mode")
            self.common = CommonWeights(common_mib << 20, packed=not common_raw, reads=shared_reads)
        self.c = c
        self.mx = c.get("quantization_config", {}).get("quant_method") == "mxfp4"
        self.demand = DemandPool(demand_mib * (1 << 20)) if ordered_down or demand_mib else None
        self.direct_mx = direct_mx or bool(map_mib) or self.demand is not None
        self.maps = ExpertMaps(map_mib * (1 << 20))
        if self.direct_mx and (not self.mx or page_mib or not hasattr(self.weights, "root")):
            raise ValueError("direct mode needs local MXFP4 shards and no page cache")
        self.pages = PageCache(page_mib * (1 << 20), native=native, mapped=mapped_pages)
        self.eps = c["rms_norm_eps"]
        self.reset()

    def close(self):
        if self.common:
            self.common.close()
        if self.demand is not None:
            self.demand.close()
        self.maps.close()
        self.pages.close()

    def reset(self):
        self.past = {}
        self.position = 0

    def project(self, x, name, transpose=True):
        # Cap each source tile at 32 MiB, including dense 512 MiB BF16 tensors.
        shard = self.weights.shard(name)
        tensor = shard.info[name]
        rows, cols = tensor["shape"]
        block = max(1, (32 << 20) // (cols * (4 if tensor["dtype"] == "F32" else 2)))
        common = self.common if tensor["dtype"] == "BF16" else None
        sparse = not transpose and name.endswith(".feed_forward.shared_down_proj")
        if rows <= block and not common:
            w = shard.get(name)
            return x @ (w.T if transpose else w)
        out = np.zeros((len(x), rows if transpose else cols), "f")
        for a in range(0, rows, block):
            b = min(a + block, rows)
            if common:
                w = common.tile(shard, name, a, b, cols, x[:, a:b] if sparse else None)
            else:
                w = shard.get(name, a, b - a).reshape(-1, cols)
            if transpose:
                out[:, a:b] = x @ w.T
            else:
                out += x[:, a:b] @ w
        return out

    def moe(self, x, layer, get):
        c = self.c
        ids, prob = route(
            x,
            get("gate_kernel"),
            get("router_bias"),
            c["num_experts_per_tok"],
            c["moe_routed_scaling_factor"],
        )
        prefix = f"layers.{layer}.feed_forward."
        shared = self.project(
            relu2(self.project(x, prefix + "shared_up_proj", False)),
            prefix + "shared_down_proj",
            False,
        )
        out = norm(shared, get("shared_expert_output_norm.scale"), self.eps)
        for expert in np.unique(ids):
            rows, slots = np.nonzero(ids == expert)
            if self.direct_mx:
                def project(v, suffix, skip):
                    pair = self.maps.pair(prefix + suffix, expert, self.weights.shard)
                    if self.demand is not None and suffix == "down_proj":
                        return self.demand.down((layer, int(expert)), v, pair)
                    return direct(v, *pair, skip=skip)

                h = relu2(project(x[rows], "up_proj", False))
                y = project(h, "down_proj", True)
            elif self.mx:

                def pair(name):
                    return get(name, expert), get(name + "_scale", expert)

                h = relu2(dense(x[rows], *pair("up_proj"), native=self.pages.native))
                y = self.pages.down((layer, int(expert)), h, lambda: pair("down_proj"))
            else:
                h = relu2(x[rows] @ get("up_proj", expert))
                y = h @ get("down_proj", expert)
            y = norm(y, get("expert_output_norm.scale", expert), self.eps)
            out[rows] += y * prob[rows, slots, None]
        return out

    def forward(self, ids):
        """Consume a chunk and return last-position logits. Call reset between sequences."""
        logits, states = self._forward([ids], [(self.position, self.past)])
        self.position, self.past = states[0]
        return logits[0]

    def _forward(self, chunks, states):
        """Read weights once per layer and expert. Split only the attention paths."""
        c = self.c
        if not chunks or len(chunks) != len(states):
            raise ValueError("one state per sequence required")
        if self.common:
            self.common.refresh()
        spans = []
        end = 0
        for ids, (pos, _) in zip(chunks, states):
            if not len(ids) or pos + len(ids) > c["max_position_embeddings"]:
                raise ValueError("empty input or context limit exceeded")
            spans.append(slice(end, end + len(ids)))
            end += len(ids)
        get = self.weights.get
        x = np.stack([get("tok_embeddings.weight", int(t)) for ids in chunks for t in ids])
        caches = [{} for _ in chunks]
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
            qkv = self.project(h, f"layers.{i}.attention.wqkv.weight")
            q_scale = layer("attention.q_norm.weight")
            k_scale = layer("attention.k_norm.weight")
            attention = []
            for span, (pos, past), cache in zip(spans, states, caches):
                output, cache[i] = attend(
                    qkv[span], q_scale, k_scale,
                    c["num_attention_heads"], c["num_key_value_heads"],
                    self.eps, window, theta, past.get(i), pos,
                )
                attention.append(output)
            a = np.concatenate(attention) if len(attention) > 1 else attention[0]
            branch = self.project(a, f"layers.{i}.attention.wo.weight")
            x = residual(
                x,
                norm(branch, layer("post_attention_norm.weight"), self.eps),
                layer("post_attention_residual.scale"),
            )
            h = norm(x, layer("ffn_norm.weight"), self.eps)
            if i < c["num_dense_blocks"]:
                prefix = f"layers.{i}.feed_forward."
                branch = self.project(
                    relu2(self.project(h, prefix + "up.weight")), prefix + "down.weight"
                )
            else:
                branch = self.moe(h, i, ffn)
            x = residual(
                x,
                norm(branch, layer("post_ffn_norm.weight"), self.eps),
                layer("post_ffn_residual.scale"),
            )
        last = norm(x[[s.stop - 1 for s in spans]], get("norm.weight"), self.eps)
        # A full Ergo output matrix alone has 2^31 entries.
        logits = self.project(last, "output.weight")
        if not np.isfinite(logits).all():
            raise ArithmeticError("nonfinite logits")
        return logits, [(p + len(ids), cache) for (p, _), ids, cache in zip(states, chunks, caches)]

    def generate_many(self, prompts, tokens):
        """Decode independent requests together. Remove finished rows after each step."""
        chunks = [list(ids) for ids in prompts]
        if not chunks or tokens < 1:
            raise ValueError("provide prompts and a positive token count")
        if any(not ids or len(ids) + tokens - 1 > self.c["max_position_embeddings"]
               or any(t < 0 or t >= self.c["vocab_size"] for t in ids) for ids in chunks):
            raise ValueError("invalid prompt, token ID or context limit")
        outputs = [[] for _ in chunks]
        active = list(range(len(chunks)))
        states = [(0, {}) for _ in chunks]
        for _ in range(tokens):
            logits, updated = self._forward(chunks, states)
            live, chunks, states = [], [], []
            for i, token, state in zip(active, logits.argmax(-1).tolist(), updated):
                outputs[i].append(token)
                if token != self.c["eos_token_id"]:
                    live.append(i)
                    chunks.append([token])
                    states.append(state)
            if not live:
                break
            active = live
        return outputs

    def generate(self, ids, tokens):
        self.reset()
        for _ in range(tokens):
            token = int(self.forward(ids).argmax())
            yield token
            if token == self.c["eos_token_id"]:
                return
            ids = [token]
