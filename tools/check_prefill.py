"""Replay published Transformers choices and the three-question fixture offline."""

import argparse
import json
from pathlib import Path

from pagemoe.adapters import MODELS
from pagemoe.batch import batch, verify
from pagemoe.qwen import Decoder


def check(model, record):
    ref = record["reference"]
    if ref["revision"] != model.spec.revision:
        raise ValueError("wrong checkpoint revision")
    decisions = 0
    for row in ref["results"]:
        if model.ids(row["prompt"]) != row["input_ids"]:
            raise ValueError("tokenizer or template changed")
        expected = row["tokens"]
        output = list(model.generate(row["prompt"], len(expected)))
        if expected[-1] in model.spec.eos:
            # Check the actual EOS choice too. generate() suppresses the stop token.
            ids = row["input_ids"] + output
            kv = model.allocate(len(ids))
            for i in range(0, len(ids), model.tile):
                logits = model._chunk(ids[i:i + model.tile], i, kv, i + model.tile >= len(ids))
            output.append(int(logits.argmax()))
        if output != expected:
            raise ValueError(f"reference mismatch on {row['prompt']}")
        decisions += len(output)
    prompts = [f"{record['document']}\n\nQuestion: {q}" for q in record["questions"]]
    result = batch(model, prompts, record["limit"])
    verify(record["trials"][0]["independent"], result)
    return dict(model=model.spec.name, reference_ids=decisions, replies=len(prompts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    args = parser.parse_args()
    reports = json.loads((Path(__file__).resolve().parents[1] / "docs/models.json").read_text())
    for report in reports:
        key = report["key"]
        print(json.dumps(check(Decoder(args.cache / key, MODELS[key]), report)), flush=True)
