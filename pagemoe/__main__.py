"""CLI for local generation, sizing and a pinned smoke test."""

import argparse
import hashlib
import http.client
import json
import shutil
import time
import urllib.request
from pathlib import Path

from .adapters import MODELS
from .engine import Ergo

TINY = "trl-internal-testing/tiny-ErgoForCausalLM"
REVISION = "4d10385596046c3828024ea8a1e79352278f97d5"
FILES = {
    "config.json": "3bf4c69ae0cf065d54b87e36b7e61b7fd16b15e57e6bc05617ab28b30277993b",
    "model.safetensors": "8943508d319b152c21451ea335f43c9688bf5487b13c7edd7437f507f6917331",
}


def tiny(root):
    root.mkdir(parents=True, exist_ok=True)
    for name, digest in FILES.items():
        target = root / name
        if target.exists():
            if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
                raise ValueError(f"{target} has an unexpected digest, choose another directory")
            continue
        url = f"https://huggingface.co/{TINY}/resolve/{REVISION}/{name}"
        with urllib.request.urlopen(url, timeout=90) as r:
            data = r.read(52 << 20)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("tiny checkpoint digest mismatch")
        with target.open("xb") as out:
            out.write(data)
    return root


def ergo_traffic():
    parts = dict(
        attention=64*(10240+8192)*8192*2,
        dense_ffn=2*32768*8192*2,
        shared_up=63*8192*8192*2,
        shared_down=63*8192*8192*2,
        routed_up=63*8*4096*8192*17//32,
        routed_down=63*8*4096*8192*17//32,
        head=262144*8192*2,
        gates=63*8192*256*2,
        # F32 embedding, final norm, 6 norms/gates per block, Q/K scales,
        # 8 routed norms, shared norm and 256 router biases per sparse layer.
        other=2*8192*4 + 64*(6*8192+2*128)*4 + 63*(9*8192+256)*4,
    )
    return dict(one_position_bytes=sum(parts.values()), components=parts)


def plan(context, root):
    if not 1 <= context <= 1048576:
        raise ValueError("context must be in [1, 1048576]")
    size = 625993710592
    free = shutil.disk_usage(root).free
    # Layer 0 is dense. Per expert two matrices, two scale tables, one norm.
    return dict(
        checkpoint="Amazon-FMR/Ergo",
        tensor_bytes=size,
        # Single input ID, cold logical tensor payload, excluding shard headers.
        traffic=ergo_traffic(),
        free_bytes=free,
        free_space_covers_tensor_payload=free >= size,
        context=context,
        fp32_kv_bytes=2 * 8 * 128 * 4 * (16 * context + 48 * min(512, context)),
        routed_projection_bytes_per_token_no_reuse=63 * 8 * 2 * 4096 * 8192 * 17 // 32,
        channel_bytes=4096,
    )


def ollama(model, prompt, tokens):
    """Talk only to the local daemon, with no model pulls or cloud-tag fallback."""

    def call(endpoint, body=None):
        conn = http.client.HTTPConnection("127.0.0.1", 11434, timeout=120)
        try:
            conn.request(
                "POST" if body else "GET",
                "/api/" + endpoint,
                json.dumps(body) if body else None,
                {"Content-Type": "application/json"},
            )
            r = conn.getresponse()
            if r.status != 200:
                raise ValueError(f"Ollama {endpoint} returned HTTP {r.status}")
            return json.loads(r.read())
        finally:
            conn.close()

    local = [
        m
        for m in call("tags")["models"]
        if m["name"] == model and m["details"].get("format") == "gguf" and not m.get("remote_host")
    ]
    if not local or "cloud" in model.lower():
        raise ValueError("use the exact tag of an installed local GGUF")
    result = call(
        "generate",
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": 0,
            "options": {"temperature": 0, "num_predict": tokens},
        },
    )
    return dict(
        backend="ollama",
        model=model,
        digest=local[0]["digest"],
        output=result["response"],
        tokens=result["eval_count"],
        generation_ns=result["eval_duration"],
    )


def main():
    p = argparse.ArgumentParser(prog="pagemoe")
    commands = p.add_subparsers(dest="cmd", required=True)
    info = commands.add_parser("plan", help="size Amazon's MXFP4 release offline")
    info.add_argument("--context", type=int, default=4096)
    info.add_argument("--disk", type=Path, default=Path.cwd())
    demo = commands.add_parser("tiny", help="fetch and verify a ~50 MB random checkpoint")
    demo.add_argument("--dir", type=Path, default=Path.home() / ".cache" / "pagemoe" / REVISION)
    run = commands.add_parser("run", help="greedy raw continuation on local Ergo shards")
    run.add_argument("root", type=Path)
    run.add_argument(
        "--native", action="store_true", help="use the optional CPU extension for MXFP4 decode"
    )
    run.add_argument(
        "--direct", action="store_true",
        help="map local MXFP4 experts read-only and skip zeros in their original layout",
    )
    run.add_argument("--map-mib", type=int, default=0,
                     help="retain original expert mappings up to this many MiB (implies --direct)")
    run.add_argument("--common-mib", type=int, default=0,
                     help="RAM ceiling for losslessly cached BF16 projection blocks (needs CPU extension)")
    run.add_argument("--common-raw", action="store_true", help="cache uncompressed BF16 blocks instead")
    run.add_argument("--shared-reads", type=int,
                     help="cap reads per 32 MiB shared down tile, 0 means all exact nonzero runs")
    group = run.add_mutually_exclusive_group(required=True)
    group.add_argument("--ids", type=int, nargs="+")
    group.add_argument("--prompt")
    run.add_argument("--also-ids", type=int, nargs="+", action="append",
                     help="repeat for independent sequences sharing each layer read with --ids")
    run.add_argument("--ordered-down", action="store_true",
                     help="read MXFP4 rows directly in transposed reduction order")
    run.add_argument("--demand-mib", type=int, default=0,
                     help="retain transformed rows after repeated demand (implies --ordered-down)")
    run.add_argument("--mapped-pages", action="store_true",
                     help="tiled conversion and live mapped reads with --native and --page-mib")
    run.add_argument("--page-mib", type=int, default=0, help="temporary MXFP4 page cache on disk")
    stream = commands.add_parser("stream", help="explicit on-demand weight reads over HTTPS")
    stream.add_argument("checkpoint", choices=["tiny", "ergo"])
    stream.add_argument(
        "--fetch",
        action="store_true",
        required=True,
        help="allow remote range access and disclosure of access patterns",
    )
    stream.add_argument(
        "--limit-mib",
        type=int,
        required=True,
        help="maximum requested response payload in MiB including retries",
    )
    stream.add_argument(
        "--ram-mib", type=int, default=64, help="raw range cache size, excludes math scratch and KV"
    )
    stream.add_argument("--ids", nargs="+", type=int, required=True)
    stream.add_argument("--tokens", type=int, default=1)
    stream.add_argument("--native", action="store_true")
    commands.add_parser("models", help="show native dense checkpoints and memory sizes offline")
    fit = commands.add_parser("fit", help="estimate RAM and disk fit without downloading")
    fit.add_argument("--json", action="store_true", help="return exact byte counts and file placement")
    fit.add_argument("model", nargs="?", choices=MODELS)
    fit.add_argument("--cache", type=Path, default=Path(".cache"))
    fit.add_argument("--spill", type=Path, help="existing second cache directory on another drive")
    tune = commands.add_parser("tune", help="compare standard and parallel reads on a cached model offline")
    tune.add_argument("model", choices=MODELS)
    tune.add_argument("--cache", type=Path, default=Path(".cache"), help="existing checkpoint cache")
    ask = commands.add_parser("ask", help="answer one or more questions with a single KV buffer")
    ask.add_argument("model", choices=MODELS)
    ask.add_argument("prompts", nargs="+")
    ask.add_argument("--document", type=Path, help="prepend a local UTF-8 document to each question")
    ask.add_argument("--verify", action="store_true", help="compare IDs against independent prompts using the original kernel")
    ask.add_argument("--lanes", type=int, choices=range(1, 9), default=1,
                     help="decode this many independent answers per weight scan, with separate KV buffers")
    ask.add_argument("--tokens", type=int, default=48)
    chat = commands.add_parser("chat", help="stream replies to independent prompts until /quit")
    chat.add_argument("model", choices=MODELS)
    chat.add_argument("--tokens", type=int, default=96)
    chat.add_argument("--reuse-mib", type=int, default=0,
                      help="retain one prompt KV buffer up to this size for repeated chat prefixes")
    for command in (ask, chat):
        command.add_argument("--resident-mib", type=int, default=0,
                             help="adaptive packed block cache ceiling (local window only)")
        command.add_argument("--draft", type=Path, help="local verified Qwen3 0.6B directory for greedy speculation")
        command.add_argument("--draft-tokens", type=int, choices=range(1, 8), default=5)
        command.add_argument("--draft-prefill", action="store_true", help="verify guesses in the final prompt group")
        command.add_argument("--fixed-draft", action="store_true", help="disable cost-based early stopping")
        command.add_argument("--auto", action="store_true", help="size reads from available RAM, adapt during use")
        command.add_argument("--spill", type=Path, help="existing second cache directory on another drive")
        src = command.add_mutually_exclusive_group(required=True)
        src.add_argument("--fetch", action="store_true", help="fetch verified files into RAM")
        src.add_argument("--cache", type=Path, help="store verified files in CACHE/MODEL")
        src.add_argument("--directory", type=Path, help="read verified files offline from this directory")
    qwen = commands.add_parser("qwen", help="native 4-bit Qwen3-0.6B CPU inference")
    for command in (ask, chat, qwen):
        scheduling = command.add_mutually_exclusive_group()
        scheduling.add_argument("--adaptive", action="store_true",
                                help="measure layers and switch readers online (default window 8 MiB)")
        scheduling.add_argument("--readers", type=int, choices=range(17), default=0,
                             help="read and compute in parallel row ranges with --window-mib (0 disables)")
        proposal = command.add_mutually_exclusive_group()
        proposal.add_argument("--device-draft", dest="lookup", action="store_const", const="device", default=False,
                              help="measure verifier cost once for this decoder and learn from committed prefixes")
        proposal.add_argument("--paced", dest="lookup", action="store_const", const="paced", default=False,
                              help="start with one guess and grow after verified source matches")
        proposal.add_argument("--metered", dest="lookup", action="store_const", const="metered", default=False,
                              help="limit speculative work relative to plain greedy decoding")
        proposal.add_argument("--guarded-repair", dest="lookup", action="store_const", const="guarded", default=False,
                              help="protect the lookup pass count on the same greedy transcript")
        proposal.add_argument("--repair", dest="lookup", action="store_const", const="repair", default=False,
                              help="verify repeated source edits and transfer target corrections (one lane)")
        proposal.add_argument("--lookup", action="store_true",
                             help="verify repeated text up to one tile at a time (single lane)")
        command.add_argument(
            "--window-mib", type=int, default=0,
            help="stream packed matrices through this many MiB (local files only, 0 maps all)",
        )
        command.add_argument(
            "--tile", type=int, choices=range(65), default=8, metavar="0..64",
            help="prompt positions per packed weight scan (default 8, 0 uses the original kernel)",
        )
    for command in (chat, qwen):
        command.add_argument("--stats", action="store_true",
                             help="show first token, decode speed and peak memory after each interactive reply")
    qwen.add_argument("prompt", nargs="?")
    qwen.add_argument(
        "--interactive",
        action="store_true",
        help="keep the weights loaded for multiple independent prompts",
    )
    qwen.add_argument("--tokens", type=int, default=48)
    source = qwen.add_mutually_exclusive_group(required=True)
    source.add_argument("--fetch", action="store_true", help="download 347 MB into RAM for this run")
    source.add_argument(
        "--cache", type=Path, help="download missing files once, then use the verified local copy"
    )
    source.add_argument("--directory", type=Path, help="read verified local files offline")
    local = commands.add_parser("ollama", help="separate adapter for installed local GGUF models")
    local.add_argument("model")
    local.add_argument("prompt")
    for cmd in (run, local):
        cmd.add_argument("--tokens", type=int, default=8)
    from . import gguf
    gguf_fit = commands.add_parser("gguf-fit", help="estimate CPU GGUF memory and missing disk bytes offline")
    gguf_fit.add_argument("--json",action="store_true")
    gguf_fit.add_argument("--directory",type=Path,default=Path(".cache/gguf"))
    gguf.configure(commands.add_parser("gguf", help="run a local experimental Qwen3 CPU server"))
    args = p.parse_args()
    if args.cmd in ("ask", "chat"):
        if args.resident_mib < 0 or (args.resident_mib and not (args.auto or args.window_mib or args.adaptive)):
            p.error("--resident-mib needs --auto, --adaptive or a positive --window-mib")
        if args.draft and (args.lookup or args.tile < 2 or getattr(args, "lanes", 1) != 1
                           or MODELS[args.model].tokenizer != MODELS["qwen3"].tokenizer):
            p.error("--draft needs a Qwen3 target, one lane, tile >=2 and no --lookup")
        if not args.draft and (args.draft_prefill or args.fixed_draft or args.draft_tokens != 5):
            p.error("draft length options need --draft")
        if args.spill and not args.cache:
            p.error("--spill requires --cache")
        if args.auto and (args.fetch or args.window_mib or args.readers or args.adaptive or args.tile != 8):
            p.error("--auto requires --cache or --directory and replaces manual reader, window and tile settings")
    if getattr(args, "reuse_mib", 0) < 0:
        p.error("--reuse-mib cannot be negative")
    if getattr(args, "adaptive", False) and not args.window_mib:
        args.window_mib = 8
    if getattr(args, "readers", 0):
        from . import _cpu

        if args.window_mib <= 0 or args.readers > getattr(_cpu, "MAX_READERS", 0):
            p.error("use --readers with --window-mib on macOS or a Linux PAGEMOE_OPENMP=1 build")
    if getattr(args, "lookup", False) and (args.tile < 2 or getattr(args, "lanes", 1) != 1):
        p.error("--lookup requires one lane and --tile 2 through 64")
    if getattr(args, "window_mib", 0) and (args.window_mib < 0 or args.fetch):
        p.error("use a positive --window-mib with --directory or --cache")
    try:
        if getattr(args, "tokens", 1) < 1 or getattr(args, "page_mib", 0) < 0:
            p.error("tokens must be positive and page budget nonnegative")
        if args.cmd == "gguf":
            return gguf.ask(args)
        if args.cmd == "gguf-fit":
            from .gguf_fit import display, plan as gguf_plan
            result = gguf_plan(args.directory)
            if not args.json:
                return display(result)
        elif args.cmd == "plan":
            result = plan(args.context, args.disk)
        elif args.cmd == "fit":
            from .resources import SplitCache, fit_table, memory_available, plan as model_plan

            available = memory_available()
            result = {}
            for key in ([args.model] if args.model else MODELS):
                spec = MODELS[key]
                root = args.cache/key
                if args.spill:
                    root = SplitCache(root, args.spill/key, spec)
                result[key] = model_plan(root, spec, available)
            if not args.json:
                print(fit_table(result))
                return
        elif args.cmd == "tune":
            from .readers import tune

            result = tune(args.model, args.cache)
        elif args.cmd == "models":
            result = {key: dict(model=s.name, download_bytes=s.weight_bytes + s.tokenizer[0],
                                kv_bytes_per_token=s.kv_bytes, revision=s.revision)
                      for key, s in MODELS.items()}
        elif args.cmd in ("ask", "chat"):
            from .batch import run as run_batch

            if args.cmd == "ask" and args.lanes > (args.tile or 1):
                p.error("--lanes cannot exceed the active prompt tile width")
            if args.tokens >= 1024:
                p.error("output must leave space for prompt tokens")
            result = run_batch(args)
            if result is None:
                return
        elif args.cmd == "qwen":
            from .qwen import run as run_qwen

            result = run_qwen(args)
            if result is None:
                return
        elif args.cmd == "stream":
            from . import stream as remote

            result = remote.run(args)
        elif args.cmd == "ollama":
            result = ollama(args.model, args.prompt, args.tokens)
        else:
            smoke = args.cmd == "tiny"
            if not smoke and args.also_ids and not args.ids:
                p.error("--also-ids requires --ids")
            root = tiny(args.dir) if smoke else args.root
            m = Ergo(root, 0 if smoke else args.page_mib, native=not smoke and args.native,
                     mapped_pages=not smoke and args.mapped_pages,
                     ordered_down=not smoke and args.ordered_down,
                     demand_mib=0 if smoke else args.demand_mib,
                     direct_mx=not smoke and args.direct, map_mib=0 if smoke else args.map_mib,
                     common_mib=0 if smoke else args.common_mib,
                     common_raw=not smoke and args.common_raw,
                     shared_reads=None if smoke else args.shared_reads)
            tokenizer = None
            if not smoke and args.prompt is not None:
                from tokenizers import Tokenizer

                tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
                ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids
                ids = [m.c["bos_token_id"]] + ids
            else:
                ids = [2, 42, 123] if smoke else args.ids
            start = time.perf_counter()
            try:
                if not smoke and args.also_ids:
                    output = m.generate_many([ids, *args.also_ids], args.tokens)
                else:
                    output = list(m.generate(ids, 6 if smoke else args.tokens))
                common = m.common.stats() if m.common else None
            finally:
                m.close()
            result = dict(
                backend="native-direct" if m.direct_mx else "native",
                random_checkpoint=smoke or None,
                generated=output,
                seconds=time.perf_counter() - start,
                shard_bytes=sum(s.bytes for s in m.weights.files.values()),
                mapped_bytes=sum(s.mapped_bytes for s in m.weights.files.values()),
                map_hits=m.maps.hits,
                map_misses=m.maps.misses,
                map_reused_bytes=m.maps.hit_bytes,
                map_peak_retained_bytes=m.maps.peak,
                page_hits=m.pages.hits,
                page_bytes=m.pages.read,
                page_writes=m.pages.written,
            )
            if m.demand is not None:
                result["backend"] = "native-demand" if m.demand.budget else "native-ordered"
                result["demand"] = dict(builds=m.demand.builds, hits=m.demand.hits,
                                        bypasses=m.demand.bypasses, peak_bytes=m.demand.peak)
            if common:
                result["common_bf16"] = common
            if tokenizer:
                result["text"] = tokenizer.decode(output)
            if smoke and output != [192220, 159733, 157013, 39768, 4986, 160121]:
                raise ValueError("tiny token regression")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (ValueError, OSError, KeyError, ArithmeticError, ImportError, MemoryError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
