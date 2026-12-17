"""Bind historical results to original inputs and check path-remapped replacements."""
from hashlib import sha256
from pathlib import Path

# First hash from 7ae2c60, second from f63c557. These identify distinct builds.
PINS = {
    "docs/codec.wasm": (
        "3dc8fa5dc21ee0b0a90541abab560922f39a732f20eb526775db51a746ccffd8",
        "4427b5d45de1333a146d634e4789070ff269c5f629a50b76993aea970cb296af",
    ),
    "docs/codec-half.wasm": (
        "b3edd400d4ee4819b944f835ac1ba5b7b6eb3875ec330626183b472aeb9405cd",
        "c85e785c75fb4154a0556fa620873c4c5179fefbb4483c4e4c57da17532ac128",
    ),
    "docs/expert-pair.wasm": (
        "973d71f64283060fc845a8f877e1104f9f1ef8b3901b424963df363ce45e5760",
        "5485ef3c266f20846255687f5cd3e9828efdd54f9cd7d20daebe8da138810471",
    ),
    "docs/expert-window.wasm": (
        "fff3b537262b4224e7f475c1f44b0af0683d6d4ee7c81d05f85615d7d8ad4a25",
        "094aa603244fc69646bacd4ed817dcc16c4e95fb3cf60bb3b9b951822d691830",
    ),
    "docs/expert-fleet.wasm": (
        "cc795e4bc5ecb7ad736257d5bf0ed4c932a1308a48e06c8ef216e59f9c82f0c6",
        "d669cac804b4e7eb5f7ba3b8866d5df85010f6c7e649f16e4db610fb14dac3c1",
    ),
    "integrations/live/window.sh": (
        "7bf9115e10d1e5d82543d353ca351c8f17469f1000a8e2e7c4198275c940b299",
        "b4bcb34265d69d2e3ccfd985395adbce907723612631abe1611fc7380a818a02",
    ),
    "integrations/live/fleet.sh": (
        "5313b60e98eb3733d68bbaa95fc44553398b51e0e42c8ddd3e4667c83ad5b146",
        "1146729171428c562ac9345d2bbe0b5b9a1aff7725212135d2c4c0a38fd231d5",
    ),
}


def historical_digest(name):
    """Validate today's asset first. Only then return the archived trial's pin."""
    current = sha256(Path(name).read_bytes()).hexdigest()
    if name not in PINS:
        return current
    original, remapped = PINS[name]
    if current != remapped:
        raise ValueError(f"unreviewed asset change in {name}")
    return original
