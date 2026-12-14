"""Equal-backend CPU test with complete greedy replies and exact ID checks."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import tempfile
import time
from types import SimpleNamespace
import urllib.request

import psutil
from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.bench import timing
from research.duel import GGUF, gguf_name
from research.scale import download

MODELS_GGUF = {
    "32B": GGUF[0],
    "4B": ("4B", "Q4_K_M", "bc640142c66e1fdd12af0bd68f40445458f3869b", 2497280256,
           "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"),
}
# Frozen public editing task. No secret templates or answers in the policy.
MEMO = """The north entrance will reopen on Tuesday morning after the new ramp has been inspected. Staff should continue using the west entrance until the facilities team removes the temporary signs.

Visitors attending the afternoon workshop should check in at the blue desk beside the stairs. Please allow ten minutes for registration and bring a printed copy of your booking confirmation.

The library will remain open during the repairs. Quiet study spaces are available on the second floor, and the reading room has moved to the courtyard building for the rest of the month.

Anyone who needs help reaching the new location can call the front office before noon. A volunteer will meet you at the west entrance and walk with you to the correct room."""
EDIT = ("Return only the complete revised memo. Change Tuesday to Thursday and blue to green. "
        "Preserve all other words, punctuation and paragraph breaks. No introduction or quotation marks.\n\n"+MEMO)
TASKS = {
    "memo": EDIT,
    "guide": ("Write an accessible 190-word guide to why a laptop can run out of memory even with "
              "free space on its drive. Use exactly three paragraphs without headings. Explain RAM, "
              "storage, and swapping. End with a practical recommendation."),
    "code": ("Write only a complete Python function named moving_average(values, window) in a single "
             "Python markdown code block. Include a docstring with two doctest examples and explanatory "
             "comments. Return all full-window arithmetic averages in O(n) time. Raise ValueError for "
             "nonpositive window size. Return [] when the window exceeds the input length."),
}
STRATEGIES = ("plain", "stock2", "stock5", "stock12", "ngram", "deferred", "splice", "adaptive")
POLICIES = ("deferred", "splice", "adaptive")


def stage(root, size):
    if os.getenv("GITHUB_ACTIONS") != "true":
        raise ValueError("automatic staging only on ephemeral CI")
    files = (MODELS_GGUF[size], GGUF[1])
    if shutil.disk_usage(root).free < sum(item[3] for item in files)+(1 << 30):
        raise ValueError("insufficient temporary storage")
    download(MODELS["qwen3"], "tokenizer.json", root)
    for item in files:
        key, _, rev, n, sha = item
        name = gguf_name(item)
        base = f"https://huggingface.co/Qwen/Qwen3-{key}-GGUF/resolve/{rev}/"
        download(SimpleNamespace(base=base, files={name: (n, sha)}), name, root)


def verify(path, n, sha):
    if path.stat().st_size != n:
        raise ValueError(f"wrong size for {path.name}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    if h.hexdigest() != sha:
        raise ValueError(f"digest mismatch for {path.name}")


def flags(root, size, mode, threads):
    args = ["-m", str(root/gguf_name(MODELS_GGUF[size])), "-ngl", "0", "-t", str(threads),
            "-tb", str(threads), "-c", "1536", "-np", "1", "--no-warmup", "--no-cache-prompt",
            "--no-repack", "--no-context-shift", "--cache-ram", "0"]
    if mode != "plain":
        spec = "ngram-simple,draft-simple" if mode == "ngram" else "draft-simple"
        depth = {"stock2": 2, "stock12": 12, "adaptive": 32, "splice": 32}.get(mode, 5)
        args += ["--spec-type", spec, "-md", str(root/gguf_name(GGUF[1])), "-ngld", "0",
                 "--spec-draft-n-max", str(depth)]
        if mode == "ngram":
            args += ["--spec-ngram-simple-size-n", "3", "--spec-ngram-simple-size-m", "24"]
    return args


def complete(url, ids):
    request = dict(prompt=ids, n_predict=512, temperature=0, seed=42, stream=True,
                   cache_prompt=False, return_tokens=True)
    req = urllib.request.Request(url+"/completion", json.dumps(request).encode(),
                                 {"Content-Type": "application/json"})
    stamps, tokens, pieces, final = [], [], [], None
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1500) as stream:
        for line in stream:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            obj = json.loads(line[6:])
            for token in obj.get("tokens", []):
                tokens.append(token)
                stamps.append((time.perf_counter()-start)*1000)
            pieces.append(obj.get("content", ""))
            if obj.get("stop"):
                final = obj
    elapsed = (time.perf_counter()-start)*1000
    if not final or not tokens or final.get("truncated"):
        raise ValueError("empty or truncated context")
    t = final["timings"]
    if t["prompt_n"] != len(ids) or t.get("cache_n", 0) or t["predicted_n"] not in (len(tokens), len(tokens)+1):
        raise ValueError(f"inconsistent request accounting {t}, {len(tokens)} IDs")
    return dict(ids=tokens, input_ids=ids, output="".join(pieces), token_ms=stamps,
                stop=final.get("stop_type"), server=t, **timing(stamps, elapsed))


def run(binary, root, size, mode, task, threads, tokenizer):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    url = "http://127.0.0.1:"+port
    args = [str(binary), *flags(root, size, mode, threads), "--host", "127.0.0.1", "--port", port]
    env = dict(os.environ, PAGEMOE_POLICY=mode if mode in POLICIES else "stock")
    ids = tokenizer.encode(MODELS["qwen3"].chat(TASKS[task]), add_special_tokens=False).ids
    with tempfile.TemporaryFile(mode="w+") as log:
        begin = time.perf_counter()
        proc = subprocess.Popen(args, env=env, stdout=log, stderr=log)
        try:
            while True:
                if proc.poll() is not None or time.perf_counter()-begin > 600:
                    raise RuntimeError("server startup failed")
                try:
                    with urllib.request.urlopen(url+"/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(.1)
            server = psutil.Process(proc.pid)
            linux = platform.system() == "Linux"
            before = server.io_counters().read_bytes if linux else None
            load = time.perf_counter()-begin
            reply = complete(url, ids)
            read = server.io_counters().read_bytes-before if linux else None
            if linux:
                status = Path(f"/proc/{proc.pid}/status").read_text()
                peak = int(re.search(r"VmHWM:\s+(\d+)", status)[1])*1024
            else:
                peak = None
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            log.seek(0)
            lines = log.read()
            if "reply" not in locals():
                print(lines[-1600:], flush=True)
    rounds = [list(map(int, r)) for r in re.findall(r"PMROUND (\d+) (\d+) (\d+) (\d+) (\d+) (\d+)", lines)]
    if bool(rounds) != (mode in POLICIES):
        raise ValueError("missing or unexpected adapter trace")
    return dict(mode=mode, task=task, size=size, threads=threads, load_s=load, rounds=rounds,
                peak_rss_bytes=peak, storage_read_bytes=read, **reply)


def quality(row):
    text = row["output"].strip()
    length = len(row["ids"])-int(row["ids"][-1] in MODELS["qwen3"].eos)
    eligible = row["stop"] == "eos" and 128 <= length <= 512
    if row["task"] == "memo":
        matches = text == MEMO.replace("Tuesday", "Thursday").replace("blue", "green")
    elif row["task"] == "guide":
        matches = len(text.split("\n\n")) == 3 and all(x in text.lower() for x in ("ram", "storage", "swap"))
    else:
        import ast
        code = re.fullmatch(r"```python\s*\n(.+?)\n```", text, re.S)
        try:
            functions = [n for n in ast.parse(code[1]).body if isinstance(n, ast.FunctionDef)] if code else []
            matches = (len(functions) == 1 and functions[0].name == "moving_average"
                       and (ast.get_docstring(functions[0]) or "").count(">>>") >= 2
                       and "ValueError" in text)
        except SyntaxError:
            matches = False
    return dict(content_tokens=length, eligible=eligible, task_check=matches)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("binary", type=Path)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--size", choices=MODELS_GGUF, default="4B")
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=["memo"])
    p.add_argument("--modes", nargs="+", choices=STRATEGIES, default=["stock5", "adaptive", "ngram"])
    p.add_argument("--rounds", type=int, choices=range(1, 9), default=1)
    p.add_argument("--threads", type=int, choices=range(1, 17), default=4)
    p.add_argument("--ci-fetch", action="store_true")
    args = p.parse_args()
    tok = args.tokenizer or args.root/"tokenizer.json"
    if args.ci_fetch:
        stage(args.root, args.size)
    else:
        for item in (MODELS_GGUF[args.size], GGUF[1]):
            verify(args.root/gguf_name(item), *item[-2:])
    verify(tok, *MODELS["qwen3"].tokenizer)
    tokenizer = Tokenizer.from_file(str(tok))
    host = dict(system=platform.system(), arch=platform.machine(), ram=psutil.virtual_memory().total,
                available=psutil.virtual_memory().available, cpus=psutil.cpu_count())
    print("HOST", json.dumps(host), flush=True)
    for task in args.tasks:
        for i in range(args.rounds):
            for mode in (args.modes if i%2 == 0 else args.modes[::-1]):
                print("Starting", task, mode, i, flush=True)
                row = run(args.binary, args.root, args.size, mode, task, args.threads, tokenizer)
                row.update(quality(row), repeat=i)
                print("REPLY", json.dumps(row, separators=(",", ":"), allow_nan=False), flush=True)
                if not row["eligible"]:
                    print("Outside completion gate", row["stop"], row["content_tokens"], flush=True)


if __name__ == "__main__":
    main()
