"""Opt-in Qwen3 CPU adapter for a local PageMoE build of llama-server."""
from contextlib import contextmanager
import hashlib
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

from .adapters import MODELS
from .resources import preflight

GGUF = [
    ("32B", "Q4_K_M", "938a7432affaec9157f883a87164e2646ae17555", 19762149024,
     "efd971561896866f0e910cce52761ca77b1b138090c7f15fe284676d57d1f689"),
    ("0.6B", "Q8_0", "23749fefcc72300e3a2ad315e1317431b06b590a", 639446688,
     "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
]
MODELS_GGUF = {
    "32B": GGUF[0],
    "14B": ("14B", "Q4_K_M", "530227a7d994db8eca5ab5ced2fb692b614357fd", 9001752960,
            "500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0"),
    "32B-Q2": ("32B", "Q2_K", "931c84066f88693a02ab8de820cfcd066d913241", 12344652448,
               "a44c487474fcbd04f0c9bdaf4396621585c738ffe43019efe58252ff43b7461a"),
    "4B": ("4B", "Q4_K_M", "bc640142c66e1fdd12af0bd68f40445458f3869b", 2497280256,
           "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5"),
}


def gguf_base(item):
    owner = "unsloth" if item == MODELS_GGUF["32B-Q2"] else "Qwen"
    return f"https://huggingface.co/{owner}/Qwen3-{item[0]}-GGUF/resolve/{item[2]}/"


def gguf_name(item):
    return f"Qwen3-{item[0]}-{item[1]}.gguf"


def _pipeline(stream, h, block_bytes=2 << 20):
    """One reader, one ordered SHA-256 state, two alternating buffers."""
    from concurrent.futures import ThreadPoolExecutor

    if block_bytes <= 0:
        raise ValueError("invalid buffer size")
    current, spare = bytearray(block_bytes), bytearray(block_bytes)
    length = stream.readinto(current)
    with ThreadPoolExecutor(max_workers=1) as reader:
        while length:
            future = reader.submit(stream.readinto, spare)
            h.update(memoryview(current)[:length])
            # Finish the hash before the reader may reuse this buffer.
            length = future.result()
            current, spare = spare, current


def verify(path, n, sha, *, pipeline=False):
    if path.stat().st_size != n:
        raise ValueError(f"wrong size for {path.name}")
    h = hashlib.sha256()
    if pipeline and n >= 16 << 20:
        with path.open("rb", buffering=0) as f:
            _pipeline(f, h)
    else:
        with path.open("rb") as f:
            for block in iter(lambda: f.read(4 << 20), b""):
                h.update(block)
    if h.hexdigest() != sha:
        raise ValueError(f"digest mismatch for {path.name}")


STRIPE = ("stripe", "stripe-plain")
LEDGER = ("ledger", "censored", "always")
METERED = ("paced4", "paced", "metered")
LOOKUP = (*METERED, "device", "wide", "guarded", "repair", "align", "lookup8", "lookup24", "lookup48")


def flags(root, size, mode, threads):
    args = ["-m", str(root/gguf_name(MODELS_GGUF[size])), "-ngl", "0", "-t", str(threads),
            "-tb", str(threads), "-c", "1536", "-np", "1", "--no-warmup", "--no-cache-prompt",
            "--no-repack", "--no-context-shift", "--cache-ram", "0"]
    if mode in ("relay","relay-aligned"):
        mode="stripe"
    if mode in STRIPE:
        mode = "stock1" if mode=="stripe" else "plain"
    if mode in LOOKUP or mode in ("probe","probe32"):
        cap = {"probe32":"32","wide":"32","probe":"8","device":"8","lookup8": "8", "lookup24": "24"}.get(mode, "48")
        return args + ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "3",
                       "--spec-ngram-simple-size-m", cap]
    if mode != "plain":
        spec = "ngram-simple,draft-simple" if mode == "ngram" else "draft-simple"
        depth = {**dict.fromkeys(LEDGER,1), "pair": 1, "screen": 1, "stock1": 1, "stock2": 2, "stock12": 12, "adaptive": 32, "splice": 32}.get(mode, 5)
        args += ["--spec-type", spec, "-md", str(root/gguf_name(GGUF[1])), "-ngld", "0",
                 "--spec-draft-n-max", str(depth)]
        if mode == "ngram":
            args += ["--spec-ngram-simple-size-n", "3", "--spec-ngram-simple-size-m", "24"]
    return args


def configure(parser):
    from .routes import TASKS
    parser.add_argument("--workload", choices=TASKS,
                        help="auto only: use a local task comparison, otherwise target-only plain")
    parser.add_argument("prompt", nargs="?", help="default reads stdin")
    parser.add_argument("--binary", type=Path, required=True, help="trusted PageMoE llama-server")
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--size", choices=MODELS_GGUF, default="4B")
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=None)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--download", action="store_true", help="fetch missing pinned files from Hugging Face")
    parser.add_argument("--session",action="store_true",
                        help="keep a verified server open for independent lines of stdin until EOF")
    parser.add_argument("--ollama-4b",action="store_true",
                        help="session only: use Ollama's existing qwen3:4b-instruct-2507-q4_K_M weights")
    parser.add_argument("--pipeline-verify", action="store_true",
                        help="overlap file reads with full SHA-256 verification before startup")
    parser.add_argument("--tokenizer", type=Path, help="use an existing tokenizer.json")
    parser.add_argument("--profile-dir",type=Path,help="local timing profiles, defaults to the GGUF cache")
    parser.add_argument("--reserve-restart",action="store_true",
                        help="experimental: protect one retry on weak matches with device or wide")
    parser.add_argument("--refresh-device", action="store_true",
                        help="repeat the public cost probe with --mode device or wide")
    parser.add_argument("--mode", choices=("auto", "relay", "relay-aligned", *STRIPE, "ledger", "always", "pair", "adaptive", "pulse", "screen", "stock1", "stock2", "ngram", "stock5", "plain", *LOOKUP), default="auto",
                        help="default auto checks memory and storage and only uses an already cached draft. "
                             "On a paired build use stripe for tiled prefill with one draft token, "
                             "relay for paced draft prefill, stripe-plain for target only, always for paired drafting or ledger for learned skips")


def checkpoint(root, size, draft, tokenizer, download, *, durations=None, pipeline=False):
    from .qwen import prepare

    started = time.monotonic()
    model = MODELS["qwen3"]
    files = {}
    if tokenizer:
        verify(tokenizer, *model.tokenizer)
    else:
        tokenizer = root/"tokenizer.json"
        files["tokenizer.json"] = (model.base, model.tokenizer)
    for item in [MODELS_GGUF[size]] + ([GGUF[1]] if draft else []):
        base = gguf_base(item)
        files[gguf_name(item)] = (base, item[-2:])
    if download:
        preflight(root, SimpleNamespace(files={k: v[1] for k, v in files.items()}))
    for name, (base, spec) in files.items():
        if not (root/name).exists():
            if not download:
                raise ValueError(f"missing {name}, use --download to fetch the model files")
            prepare(root, SimpleNamespace(base=base, files={name: spec}),
                    progress=lambda text: print(text, file=sys.stderr))
        verify(root/name, *spec, pipeline=pipeline)
        if durations is not None and name == gguf_name(MODELS_GGUF[size]):
            durations["shared_ms"] = 1000*(time.monotonic()-started)
            started = time.monotonic()
    if durations is not None:
        durations["extra_ms"] = 1000*(time.monotonic()-started) if draft else 0.
    return tokenizer


class LocalConnection(http.client.HTTPConnection):
    """A private Unix socket prevents proxy routing or opening a TCP listener."""
    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def stream_reply(response, prompt_size, limit, emit, start=None, *, capture=None):
    count, final, first, previous, longest = 0, None, None, None, 0.0
    first_id = None
    if start is None:
        start = time.monotonic()
    for line in response:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        event = json.loads(line[6:])
        if first_id is None and event.get("tokens"):
            first_id = time.monotonic()-start
        if capture is not None:
            for token in event.get("tokens", []):
                capture["ids"].append(token)
                capture["token_ms"].append((time.monotonic()-start)*1000)
        count += len(event.get("tokens", []))
        if count > limit or event.get("truncated") or final:
            raise ValueError("unexpected server stream")
        if event.get("content"):
            now = time.monotonic()-start
            if first is None:
                first = now
            else:
                longest = max(longest, now-previous)
            previous = now
            emit(event["content"])
        if event.get("stop"):
            final = event
    t = (final or {}).get("timings", {})
    if (not count or t.get("prompt_n") != prompt_size or t.get("cache_n", 0)
            or t.get("predicted_n") not in (count, count+1) or t["predicted_n"] > limit
            or final.get("stop_type") not in ("eos", "limit")):
        raise ValueError(f"incomplete or inconsistent server reply (received={count}, "
                         f"predicted={t.get('predicted_n')}, prompt={t.get('prompt_n')}, "
                         f"cache={t.get('cache_n')}, limit={limit})")
    if capture is not None:
        capture["server"] = t
    return dict(tokens=count, stop=final["stop_type"], decode_tps=t.get("predicted_per_second"),
                first_id_s=first_id, first_text_s=first, max_text_gap_s=longest, predictions=t["predicted_n"])


def _trace_record(line, prefix):
    # llama.cpp also writes progress fragments without a newline on stderr.
    # A controller record is a single fprintf ending in a newline. Preserve
    # the entire numeric suffix even when a progress fragment preceded it.
    if prefix in (b"PMDEVICE ", b"PMPROBE "):
        head, marker, payload = line.rpartition(prefix)
        if not marker:
            return None
        fields = payload.split()
        if len(fields)!=(6 if prefix==b"PMDEVICE " else 3) or not all(x.isdigit() for x in fields):
            raise ValueError("malformed PageMoE trace")
        return marker+payload
    return line if line.startswith(prefix) else None


def _environment(policy,prices,reserve,public_trial):
    env = {k: os.environ[k] for k in ("HOME", "PATH", "LANG", "TMPDIR") if k in os.environ}
    if policy=="relay-aligned":
        env["PAGEMOE_RELAY_ALIGNED"]="1"
        policy="relay"
    if policy=="relay":
        env["PAGEMOE_RELAY"]="1"
        policy="stripe"
    stripe = policy in STRIPE
    if stripe:
        env["PAGEMOE_STRIPE"] = "1"
        policy = "always" if policy=="stripe" else "stock"
    env["PAGEMOE_POLICY"] = policy
    if policy=="pair":
        env.update(PAGEMOE_PAIR="1",PAGEMOE_POLICY="stock")
    if policy in LEDGER:
        env["PAGEMOE_PAIR"] = "1"
        if public_trial:
            env["PAGEMOE_PUBLIC_TRIAL"] = "1"
    if policy in ("device","wide"):
        if not prices or len(prices)!=(7 if policy=="wide" else 5) or any(type(v) is not int or not 1<=v<=600000000 for v in prices):
            raise ValueError("missing or invalid device calibration")
        if reserve:
            env["PAGEMOE_RESERVE"]="1"
        env["PAGEMOE_PRICES"] = ",".join(map(str,prices))
    return env,policy,stripe


@contextmanager
def _server(command,env,log):
    secret = secrets.token_hex(32)
    headers = {"Authorization": "Bearer "+secret, "Content-Type": "application/json"}
    env["LLAMA_API_KEY"] = secret
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        path = folder+"/local.sock"
        start = time.monotonic()
        proc = subprocess.Popen([*command, "--host", path, "--no-ui"], env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=log)
        try:
            while True:
                if proc.poll() is not None or time.monotonic()-start > 600:
                    raise ValueError("server startup failed, check your CPU build and available RAM")
                conn = LocalConnection(path, 2)
                try:
                    conn.request("GET", "/health", headers=headers)
                    if conn.getresponse().status == 200:
                        break
                except OSError:
                    pass
                finally:
                    conn.close()
                time.sleep(.1)
            def request(ids,limit,emit,*,capture=None,origin=None):
                body = json.dumps(dict(prompt=ids, n_predict=limit, seed=42, temperature=0,
                                       stream=True, return_tokens=True, cache_prompt=False))
                conn = LocalConnection(path, 1500)
                begin = time.monotonic()
                try:
                    conn.request("POST", "/completion", body, headers)
                    with conn.getresponse() as response:
                        if response.status != 200:
                            raise ValueError(f"local server returned HTTP {response.status}")
                        result = stream_reply(response, len(ids), limit, emit, begin, capture=capture)
                        result.update(setup_s=begin-start, request_s=time.monotonic()-begin)
                        if origin is not None:
                            result["request_offset_s"] = begin-origin
                        if capture is not None:
                            capture["peak_rss_bytes"] = None
                            if sys.platform=="linux":
                                for line in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
                                    if line.startswith("VmHWM:"):
                                        capture["peak_rss_bytes"] = int(line.split()[1])*1024
                finally:
                    conn.close()
                return result
            yield request
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def serve(command, policy, ids, limit, emit, *, capture=None, prices=None, reserve=False, public_trial=False,
          origin=None, relay_ablation=None):
    relay = policy in ("relay","relay-aligned")
    env,policy,stripe = _environment(policy,prices,reserve,public_trial and capture is not None)
    if relay_ablation is not None:
        if not (relay and public_trial and capture is not None and relay_ablation in ("bulk","fixed","persist")):
            raise ValueError("invalid relay intervention")
        env["PAGEMOE_RELAY_"+relay_ablation.upper()]="1"
    with tempfile.TemporaryFile() as log:
        with _server(command,env,log) as request:
            result = request(ids,limit,emit,capture=capture,origin=origin)
        log.seek(0)
        prefix = {"wide":b"PMDEVICE ", "probe32":b"PMPROBE ", "device":b"PMDEVICE ", "probe":b"PMPROBE ", "pulse":b"PMPULSE ", "screen":b"PMSCREEN ", "guarded":b"PMGUARD "}.get(
            policy, b"PMMETER " if policy in METERED else (b"PMROUND ",b"PMEDIT "))
        relay_steps = []
        records = []
        paired, striped, tiles = set(), set(), set()
        if capture is not None and public_trial and policy in LEDGER:
            capture["decisions"] = []
        if capture is not None and policy in ("adaptive","pulse","screen","stock",*LEDGER):
            capture["rounds"] = []
        for line in log:
            if line.startswith(b"PMRELAY "):
                relay_steps.append(list(map(int,line.split()[1:])))
            if public_trial and policy in LEDGER and capture is not None and b"PMLEDGER " in line:
                capture["decisions"].append(list(map(int,line.rsplit(b"PMLEDGER ",1)[1].split())))
            if line.startswith(b"PMTILE "):
                _,bits,vnni = line.split()
                tiles.add((int(bits),int(vnni)))
                striped.add(int(bits))
            if line.startswith(b"PMSTRIPE "):
                striped.add(int(line.split()[1]))
            if policy in ("pair",*LEDGER) and line.startswith(b"PMPAIR "):
                paired.add(int(line.split()[1]))
            record = _trace_record(line, prefix)
            if record is not None:
                records.append(record)
            if capture is not None and "rounds" in capture and line.startswith(b"PMROUND "):
                capture["rounds"].append(list(map(int,line.split()[1:])))
        if relay:
            if result["tokens"]>2 and not relay_steps:
                raise ValueError("missing relay controller, rebuild with --pair")
            if capture is not None:
                capture["relay"]=relay_steps
            result.update(relay_steps=len(relay_steps),relay_offers=sum(x[-1] for x in relay_steps),
                          relay_slices=sum(x[4]>0 for x in relay_steps),
                          relay_single_us=relay_steps[-1][3] if relay_steps else None)
        elif relay_steps:
            raise ValueError("unexpected relay trace")
        if stripe:
            if not striped.issubset({2,3,4,6}) or (len(ids)>=4 and not striped):
                raise ValueError("prompt kernel not observed. Rebuild with --pair")
            result["stripe_bits"] = sorted(striped)
            result["tiles"] = [list(t) for t in sorted(tiles)]
            if capture is not None:
                capture["stripe_bits"] = sorted(striped)
                capture["tiles"] = result["tiles"]
        elif striped:
            raise ValueError("unexpected prompt kernel")
        needs_pair=any(x[-1] for x in relay_steps) if relay else result["tokens"]>2
        if policy in ("pair",*LEDGER):
            if not paired.issubset({2,3,4,6}) or (needs_pair and not paired):
                raise ValueError("pair kernel not observed. Use an AVX2/FMA paired build")
            result["pair_bits"]=sorted(paired)
            if capture is not None:
                capture["pair_bits"]=sorted(paired)
        result["controller_rounds"] = len(records)
        if policy in ("pulse","screen","device","probe","wide","probe32"):
            from collections import Counter
            result["draft_widths"] = dict(Counter(int(line.split()[-1]) for line in records))
            if capture is not None:
                capture[policy] = [list(map(int,line.split()[1:])) for line in records]
        if policy in METERED:
            from .meter import audit
            rows = [list(map(int, line.split()[1:])) for line in records]
            if capture is not None:
                capture["meter"] = rows
            # b13171 may finish a capped request with one ordinary final decode
            # after speculation becomes unavailable. Do not certify partial traces.
            if result["stop"] == "limit":
                result["work"] = None
            else:
                result["work"] = audit(rows, result["predictions"])
        if policy in (*LEDGER,"wide","probe32","device","probe","adaptive", "pulse", "screen", "guarded", *METERED) and needs_pair and not result["controller_rounds"]:
            raise ValueError("response unverified, missing PageMoE trace. Check the patched build")
        return result


def require_pair(binary, *, ledger=False, stripe=False, relay=False):
    """Reject unsupported hardware and stale static builds before model I/O."""
    import mmap
    import platform
    if platform.machine().lower() not in ("amd64", "x86_64"):
        raise ValueError("pair requires x86-64 with AVX2 and FMA")
    if platform.system()=="Darwin":
        flags = [set(subprocess.check_output(
            ["/usr/sbin/sysctl","-n","machdep.cpu.features","machdep.cpu.leaf7_features"],
            text=True).lower().replace("avx2.0","avx2").split())]
    else:
        flags = [set(l.split(":",1)[1].split()) for l in Path("/proc/cpuinfo").read_text().splitlines()
                 if l.startswith("flags") and ":" in l]
    if not flags or not all({"avx2","fma","f16c"} <= f for f in flags):
        raise ValueError("pair requires AVX2, FMA and F16C")
    with binary.open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as image:
        if image.find(b"PMPAIR %d") < 0:
            raise ValueError("pair needs the metered executable from integrations/llama/build.sh --pair")
        if stripe and (image.find(b"PMSTRIPE ") < 0 or image.find(b"PMTILE ") < 0):
            raise ValueError("rebuild for four-column prefill with integrations/llama/build.sh --pair")
        if relay and (image.find(b"PMRELAY ") < 0 or
                      (relay=="relay-aligned" and image.find(b"PAGEMOE_RELAY_ALIGNED")<0)):
            raise ValueError("rebuild for Relay with integrations/llama/build.sh --pair")
        if ledger and image.find(b"PMLEDGER ") < 0:
            raise ValueError("rebuild for deferred replay with integrations/llama/build.sh --pair")


def ask(args):
    from tokenizers import Tokenizer

    if not 1 <= args.tokens <= 512:
        raise ValueError("use 1–512 tokens")
    if not args.binary.is_file() or not os.access(args.binary, os.X_OK):
        raise ValueError("build the executable with integrations/llama/build.sh first")
    if getattr(args,"session",False):
        from .resident import interactive
        return interactive(args)
    if getattr(args,"ollama_4b",False):
        raise ValueError("--ollama-4b requires --session")
    prompt = args.prompt if args.prompt is not None else sys.stdin.read(65537)
    if not prompt.strip() or len(prompt) > 65536:
        raise ValueError("expected a nonempty prompt up to 65536 characters")
    started = time.monotonic()
    automatic = args.mode=="auto"
    wide = args.mode=="wide"
    device = wide or args.mode=="device"
    if args.reserve_restart and not device:
        raise ValueError("--reserve-restart requires explicit device or wide mode")
    if args.workload and not automatic:
        raise ValueError("--workload requires auto mode")
    profiles = args.profile_dir or args.directory
    if device and args.profile_dir:
        profiles.mkdir(mode=0o700,parents=True,exist_ok=True)
    if args.refresh_device and not device:
        raise ValueError("--refresh-device requires --mode device or wide")
    prices = None
    paired = args.mode in ("pair","stripe","relay","relay-aligned",*LEDGER)
    striped = args.mode in (*STRIPE,"relay","relay-aligned")
    if striped:
        require_pair(args.binary,ledger=paired,stripe=True,relay=args.mode if args.mode=="relay-aligned" else args.mode=="relay")
    elif paired:
        require_pair(args.binary,ledger=args.mode in LEDGER)
    if automatic or device or paired or striped:
        from .device import calibrate, load, save
        from .gguf_fit import estimate, threads
        from .resources import memory_available
        admission = estimate(args.directory,args.size,memory_available(),args.tokens,args.tokenizer)
        if not admission["mode"]:
            raise ValueError(admission["reason"])
        args.threads = args.threads or threads()
        if striped and not paired:
            admission.update(mode=args.mode,reason="Tiled prompt processing without a draft")
        elif paired:
            if not admission["fits_pair"]:
                raise ValueError("pair requires headroom for both target and draft. Check gguf-fit")
            admission.update(mode=args.mode,reason="Explicit two-column verification with a neural draft")
        elif args.workload:
            from .routes import recall
            route = recall(profiles,args.binary,args.size,args.threads,args.workload) if args.tokens>=128 else None
            if route and route["mode"] in ("pair",*LEDGER):
                if admission["mode"] != "pulse" or not admission["fits_pair"]:
                    route = None
                else:
                    require_pair(args.binary,ledger=route["mode"] in LEDGER)
            args.mode = route["mode"] if route else "plain"
            if args.mode in ("device","wide"):
                prices = route["prices_us"]
            admission.update(mode=args.mode, workload=args.workload,
                             reason="Paired local comparison" if route else "Short cap or no matching comparison",
                             measured_margin=route["margin"] if route else None)
        else:
            if not args.refresh_device and (device or args.tokens>=64):
                prices = load(profiles,args.binary,args.size,args.threads,wide=wide)
            if automatic:
                args.mode = "device" if prices else admission["mode"]
            if args.mode in ("device","wide"):
                admission.update(mode=args.mode,reason="Target only with a local verifier timing profile")
        print(json.dumps(dict(admission=admission,threads=args.threads)),file=sys.stderr)
    args.threads = args.threads or 2
    files_start = time.monotonic()
    pipeline = getattr(args,"pipeline_verify",False)
    path = checkpoint(args.directory, args.size, args.mode not in ("plain","stripe-plain",*LOOKUP),
                      args.tokenizer, args.download, pipeline=pipeline)
    files_s = time.monotonic()-files_start
    tokenizer = Tokenizer.from_file(str(path))
    ids = tokenizer.encode(MODELS["qwen3"].chat(prompt), add_special_tokens=False).ids
    if len(ids)+args.tokens > 1536:
        raise ValueError("prompt and reply must fit within 1536 tokens")
    if automatic or device or paired or striped:
        available = memory_available()
        if available < admission["target_budget_bytes"]:
            raise ValueError("Available memory fell below the target estimate during verification")
        if paired and available<admission["with_draft_budget_bytes"]:
            raise ValueError("Available memory fell below the pair estimate during verification")
        if args.mode in ("pulse","pair",*LEDGER) and available<admission["with_draft_budget_bytes"]:
            args.mode = "plain"
            print("Headroom fell during verification. Running target only.",file=sys.stderr)
    if args.mode in ("device","wide"):
        calibrated = prices is None
        calibration_s = 0.
        if calibrated:
            started=time.monotonic()
            print(f"Measuring verification cost with a separate public {96 if wide else 48}-token probe.",file=sys.stderr)
            profile,probe = calibrate(args.binary,args.directory,args.size,args.threads,tokenizer,wide=wide)
            save(profiles,profile)
            calibration_s=time.monotonic()-started
            prices = profile["prices_us"]
            print(json.dumps(dict(calibration=probe)),file=sys.stderr)
            if memory_available()<admission["target_budget_bytes"]:
                raise ValueError("Available memory fell during calibration")
        print(json.dumps(dict(prices_us=prices)),file=sys.stderr)
    cmd = [str(args.binary.resolve()), *flags(args.directory.resolve(), args.size, args.mode, args.threads)]
    before_server_s = time.monotonic()-started
    stats = serve(cmd, args.mode if args.mode in ("pair", "relay", "relay-aligned", *STRIPE, *LEDGER, "device", "wide", "adaptive", "pulse", "screen", "guarded", "repair", "align", *METERED) else "stock", ids, args.tokens,
                  lambda piece: print(piece, end="", flush=True),prices=prices,reserve=args.reserve_restart,
                  origin=started)
    print()
    if args.mode in ("device","wide"):
        stats.update(profile_reused=not calibrated,calibration_s=calibration_s,reserve_restart=args.reserve_restart)
    stats.update(files_s=files_s, before_server_s=before_server_s, elapsed_s=time.monotonic()-started,
                 pipeline_verify=pipeline)
    offset = stats.get("request_offset_s")
    if offset is None and (stats.get("first_id_s") is not None or stats.get("first_text_s") is not None):
        offset = before_server_s + stats["setup_s"]
    if stats.get("first_id_s") is not None:
        stats["elapsed_to_id_s"] = offset + stats["first_id_s"]
    if stats.get("first_text_s") is not None:
        stats["elapsed_to_text_s"] = offset + stats["first_text_s"]
    print(json.dumps(dict(mode=args.mode, **stats)), file=sys.stderr)
