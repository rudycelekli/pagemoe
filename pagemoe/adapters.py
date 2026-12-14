"""Verified MLX snapshots. All are dense decoders with 64-element affine groups."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Adapter:
    name: str
    revision: str
    weights: tuple
    tokenizer: tuple
    arch: str
    layers: int
    heads: int
    kv: int
    dim: int
    theta: int
    bits: int = 4
    eps: float = 1e-6
    tied: bool = True
    eos: tuple = (151643, 151645)

    @property
    def base(self):
        return f"https://huggingface.co/mlx-community/{self.name}/resolve/{self.revision}/"

    @property
    def files(self):
        return {"tokenizer.json": self.tokenizer, "model.safetensors": self.weights}

    @property
    def kv_bytes(self):
        return self.layers * self.kv * self.dim * 2 * 4

    def chat(self, prompt):
        if not prompt.strip() or "<|" in prompt or "<｜" in prompt:
            raise ValueError("use plain, nonempty text")
        if self.name.startswith("DeepSeek"):
            return f"<｜begin▁of▁sentence｜><｜User｜>{prompt}<｜Assistant｜><think>\n"
        body = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        if self.arch == "qwen3":
            return body + "<think>\n\n</think>\n\n"
        system = (
            "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
            if self.arch == "llama" else
            "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
        )
        return f"<|im_start|>system\n{system}<|im_end|>\n" + body


QWEN2_TOKENIZER = (7031673, "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf")
MODELS = {
    "smol": Adapter(
        "SmolLM2-135M-Instruct-8bit", "0f0d9b8218915bc34d401e1a340b8c049d300d5e",
        (143030401, "ec569c771e56424636be99625aba9031abc525a68a5f4ab16d678eca96fef12c"),
        (3522656, "7d27c493c729a66ecefc837280b05d948b1ed50d130eebdbf911b1b36cf38ed7"),
        "llama", 30, 9, 3, 64, 100000, bits=8, eps=1e-5, eos=(2,),
    ),
    "qwen25": Adapter(
        "Qwen2.5-0.5B-Instruct-4bit", "a5339a4131f135d0fdc6a5c8b5bbed2753bbe0f3",
        (278064920, "ddffab9cbc7bf6dde941c6724841eeca8981fcfa81ca20ff8efff1396326d153"),
        QWEN2_TOKENIZER, "qwen2", 24, 14, 2, 64, 1000000,
    ),
    "coder": Adapter(
        "Qwen2.5-Coder-0.5B-Instruct-4bit", "6b16732e5af5cd9bd600186ad59fa618867ef7a4",
        (278064920, "162e6341bc937d1880cc7f76fbb80831f4fb30684345c59a7b055a5c716d25bd"),
        QWEN2_TOKENIZER, "qwen2", 24, 14, 2, 64, 1000000,
    ),
    "qwen3": Adapter(
        "Qwen3-0.6B-4bit", "73e3e38d981303bc594367cd910ea6eb48349da8",
        (335450584, "392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2"),
        (11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
        "qwen3", 28, 16, 8, 128, 1000000,
    ),
    "qwen3-4b": Adapter(
        "Qwen3-4B-4bit", "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25",
        (2263022529, "e240c0bdc0ebb0681bf0da0f98d9719fd6ebe269a3633f81542c13e81345651d"),
        (11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
        "qwen3", 36, 32, 8, 128, 1000000,
    ),
    "deepseek": Adapter(
        "DeepSeek-R1-Distill-Qwen-1.5B-4bit", "933185be1b8f81d9a21dcfa15ff73470d3545240",
        (999901724, "52809782c0af2ebd9c8a4269baaa3f219daab4f9bdd4f54c0d5d84352dc53edd"),
        (11422778, "e20ddafc659ba90242154b55275402edeca0715e5dbb30f56815a4ce081f4893"),
        "qwen2", 28, 12, 2, 128, 10000, tied=False, eos=(151643,),
    ),
}
