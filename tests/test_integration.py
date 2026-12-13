"""Exercise local, sharded MXFP4 generation from an independent deterministic fixture."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pagemoe.engine import Ergo


def checkpoint(root):
    rng = np.random.default_rng(62)
    config = dict(
        model_type="ergo",
        num_hidden_layers=1,
        num_dense_blocks=0,
        num_experts=3,
        num_experts_per_tok=2,
        num_attention_heads=4,
        head_dim=8,
        hidden_size=32,
        num_key_value_heads=2,
        moe_routed_scaling_factor=2.828427,
        rms_norm_eps=1e-12,
        local_attention_window=4,
        global_attention_every_n_layers=4,
        max_position_embeddings=20,
        rope_theta=1e6,
        moe_expert_output_rms_norm=True,
        moe_routing_method="sigmoid_topk",
        quantization_config={"quant_method": "mxfp4"},
        vocab_size=64,
        eos_token_id=1,
    )
    (root / "config.json").write_text(json.dumps(config))

    def weight(*shape):
        return rng.normal(0, 0.08, size=shape).astype("<f4")

    outer = {
        "tok_embeddings.weight": weight(64, 32),
        "output.weight": weight(64, 32),
        "norm.weight": np.ones(32, "f"),
    }
    layer = {
        "attention.wqkv.weight": weight(64, 32),
        "attention.wo.weight": weight(32, 32),
        "attention.q_norm.weight": np.ones(8, "f"),
        "attention.k_norm.weight": np.ones(8, "f"),
    }
    for key in ("attention", "ffn"):
        layer[key + "_norm.weight"] = np.ones(32, "f")
        layer["post_" + key + "_norm.weight"] = np.ones(32, "f")
        layer["post_" + key + "_residual.scale"] = weight(32)
    ff = {
        "gate_kernel": weight(32, 3),
        "router_bias": weight(3),
        "expert_output_norm.scale": np.ones((3, 32), "f"),
        "shared_expert_output_norm.scale": np.ones(32, "f"),
    }
    for key in ("up_proj", "down_proj"):
        ff[key] = rng.integers(0, 256, size=(3, 32, 16), dtype="u1")
        ff[key + "_scale"] = rng.integers(120, 124, size=(3, 32, 1), dtype="u1")
        ff["shared_" + key] = weight(32, 32)
    layer.update({"feed_forward." + k: v for k, v in ff.items()})
    index = {}
    for i, tensors in enumerate([outer, {"layers.0." + k: v for k, v in layer.items()}]):
        shard = f"weights-{i}.safetensors"
        header = {}
        data = bytearray()
        for k, t in tensors.items():
            header[k] = dict(
                dtype="U8" if t.dtype == np.uint8 else "F32",
                shape=t.shape,
                data_offsets=[len(data), len(data) + t.nbytes],
            )
            data.extend(t.tobytes())
            index[k] = shard
        h = json.dumps(header).encode()
        h += b" " * (-len(h) % 8)
        (root / shard).write_bytes(len(h).to_bytes(8, "little") + h + data)
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))


class GenerationTests(unittest.TestCase):
    def test_shards_and_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            checkpoint(Path(folder))
            baseline = Ergo(folder)
            paged = Ergo(folder, 1)
            self.addCleanup(paged.pages.close)
            tokens = [2, 3, 15]
            for step in range(7):
                baseline.reset()
                ref = baseline.forward(tokens)
                actual = paged.forward(tokens if step == 0 else tokens[-1:])
                np.testing.assert_allclose(ref, actual, atol=1e-5)
                self.assertEqual(ref.argmax(), actual.argmax())
                tokens.append(int(ref.argmax()))
            self.assertGreater(paged.pages.hits, 5)
            self.assertGreater(paged.pages.read, 0)
            self.assertLessEqual(paged.pages.written, 2 * paged.pages.budget)
