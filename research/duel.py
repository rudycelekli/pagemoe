"""CPU integration test. Same prompt IDs, separate pinned 4-bit formats."""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from types import SimpleNamespace
import urllib.request

import psutil

from pagemoe.adapters import MODELS
from pagemoe.bench import timing, trial, process_usage
from pagemoe.qwen import Decoder
from research.scale import PROMPT, download, install

PROMPTS = {"count": PROMPT, "code": "Write a Python function to add two numbers."}
LIMIT = 8
TARGET = "qwen3-32b"
GGUF = [
    ("32B", "Q4_K_M", "938a7432affaec9157f883a87164e2646ae17555", 19762149024,
     "efd971561896866f0e910cce52761ca77b1b138090c7f15fe284676d57d1f689"),
    ("0.6B", "Q8_0", "23749fefcc72300e3a2ad315e1317431b06b590a", 639446688,
     "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
]
MODES = ["plain", "joint", "resident", "draft", "fixed", "llama", "llama-draft"]


def gguf_name(item):
    return f"Qwen3-{item[0]}-{item[1]}.gguf"


def stage(root):
    import shutil
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise ValueError("CI staging only, use existing files for local comparisons")
    if shutil.disk_usage(root).free < 42_000_000_000:
        raise ValueError("need 42 GB free on this ephemeral runner")
    for key in (TARGET, "qwen3"):
        (root/key).mkdir()
        install(MODELS[key], root/key, Path("/dev/shm"))
    for item in GGUF:
        size, quant, rev, length, sha = item
        name = gguf_name(item)
        base = f"https://huggingface.co/Qwen/Qwen3-{size}-GGUF/resolve/{rev}/"
        download(SimpleNamespace(base=base, files={name: (length, sha)}), name, root)


def page(root, mode, text, *, fuse=False, depth=5):
    start = time.perf_counter()
    m = Decoder(root/TARGET, MODELS[TARGET], auto=True)
    draft = None
    try:
        if mode in ("joint", "draft", "fixed"):
            draft = Decoder(root/"qwen3", MODELS["qwen3"], tile=32)
        m.accelerate(resident_mib=4096 if mode in ("resident", "joint", "fixed") else 0,
                     draft=draft, fixed=mode == "fixed", prefill=fuse, draft_tokens=depth)
        ids = m.ids(text)
        load = time.perf_counter()-start
        before = psutil.Process().io_counters().read_bytes
        metrics = trial(m, text, LIMIT)
        return dict(**metrics, **process_usage(), load_s=load, input_ids=ids,
                    output=m.tokenizer.decode(metrics["ids"]), window=m.window.stats(),
                    storage_read_bytes=psutil.Process().io_counters().read_bytes-before,
                    speculative=m.spec_stats, tile=m.tile)
    finally:
        m.close()
        if draft:
            draft.close()


def llama(root, mode, text, binary):
    from tokenizers import Tokenizer
    spec = MODELS[TARGET]
    ids = Tokenizer.from_file(str(root/TARGET/"tokenizer.json")).encode(
        spec.chat(text), add_special_tokens=False).ids
    url = "http://127.0.0.1:18543"
    args = [binary, "-m", str(root/gguf_name(GGUF[0])), "-ngl", "0", "-t", "4", "-tb", "4",
            "-c", "1024", "-np", "1", "--no-warmup", "--no-cache-prompt", "--no-repack",
            "--host", "127.0.0.1", "--port", "18543"]
    if mode == "llama-draft":
        args += ["--spec-type", "draft-simple", "-md", str(root/gguf_name(GGUF[1])),
                 "--spec-draft-n-max", "5"]
    start = time.perf_counter()
    proc = subprocess.Popen(args)
    try:
        while True:
            if proc.poll() is not None or time.perf_counter()-start > 300:
                raise RuntimeError("llama-server failed startup")
            try:
                with urllib.request.urlopen(url+"/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            time.sleep(0.25)
        load = time.perf_counter()-start
        server = psutil.Process(proc.pid)
        before = server.io_counters().read_bytes
        payload = dict(prompt=ids, n_predict=LIMIT, temperature=0, seed=42, stream=True,
                       cache_prompt=False, return_tokens=True)
        req = urllib.request.Request(url+"/completion", json.dumps(payload).encode(),
                                     {"Content-Type": "application/json"})
        stamps, tokens, pieces = [], [], []
        final = None
        begin = time.perf_counter()
        with urllib.request.urlopen(req, timeout=600) as stream:
            for line in stream:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                obj = json.loads(line[6:])
                for token in obj.get("tokens", []):
                    tokens.append(token)
                    stamps.append((time.perf_counter()-begin)*1000)
                pieces.append(obj.get("content", ""))
                if obj.get("stop"):
                    final = obj["timings"]
        elapsed = (time.perf_counter()-begin)*1000
        if not final or final["prompt_n"] != len(ids) or final["predicted_n"] != len(tokens):
            raise ValueError(f"llama.cpp completion accounting mismatch {final}, {tokens}")
        with open(f"/proc/{proc.pid}/status") as f:
            peak = next(int(line.split()[1])*1024 for line in f if line.startswith("VmHWM:"))
        return dict(ids=tokens, output="".join(pieces), input_ids=ids, load_s=load,
                    storage_read_bytes=server.io_counters().read_bytes-before,
                    peak_rss_bytes=peak, server=final, token_ms=stamps, **timing(stamps, elapsed))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


PAIRED = ["joint", "llama", "llama-draft"]


def compare(rows, modes=MODES):
    if len(rows) != len(modes) or {r["mode"] for r in rows} != set(modes):
        raise ValueError("incomplete comparison")
    ref = next(r for r in rows if r["mode"] == ("plain" if "plain" in modes else "joint"))
    for row in rows:
        if row["input_ids"] != ref["input_ids"] or len(row["ids"]) != LIMIT:
            raise ValueError("input or output length mismatch")
        if not row["mode"].startswith("llama") and row["ids"] != ref["ids"]:
            raise ValueError("target greedy parity failed")
        if row["mode"] in ("resident", "fixed", "joint") and not row["window"]["residency"]["hits"]:
            raise ValueError("no blocks retained")
    return all(r["ids"] == ref["ids"] for r in rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("task", choices=PROMPTS)
    p.add_argument("--stage", action="store_true")
    p.add_argument("--binary", default="llama-server")
    p.add_argument("--mode", choices=MODES)
    p.add_argument("--paired", action="store_true", help="joint vs both llama.cpp modes only")
    a = p.parse_args()
    if a.stage:
        stage(a.root)
    elif a.mode:
        text = PROMPTS[a.task]
        row = (llama(a.root, a.mode, text, a.binary) if a.mode.startswith("llama")
               else page(a.root, a.mode, text))
        row.update(mode=a.mode, task=a.task, prompt=text, ram_bytes=psutil.virtual_memory().total,
                   cpu=platform.machine(), cpus=len(os.sched_getaffinity(0)))
        print("DUEL", json.dumps(row, allow_nan=False, separators=(",", ":")), flush=True)
    else:
        rows = []
        subset = PAIRED if a.paired else MODES
        modes = subset if a.task == "count" else subset[::-1]
        for mode in modes:
            print("testing", mode, flush=True)
            child = subprocess.run([sys.executable, "-m", "research.duel", str(a.root), a.task,
                                    "--mode", mode, "--binary", a.binary], stdout=subprocess.PIPE,
                                   text=True)
            if child.returncode:
                print("failed child", mode, child.returncode, flush=True)
                continue
            for line in child.stdout.splitlines():
                if line.startswith("DUEL "):
                    print(line, flush=True)
                    rows.append(json.loads(line[5:]))
        print("all formats agree", compare(rows, subset))
