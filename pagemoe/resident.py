"""One verified GGUF process for independent requests over a private socket."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import tempfile
from time import monotonic

from .adapters import MODELS
from .gguf import STRIPE, _environment, _server, checkpoint, flags, require_pair, verify

MODES = ("plain","stock1",*STRIPE)
# https://registry.ollama.ai/v2/library/qwen3/manifests/4b-instruct-2507-q4_K_M
OLLAMA = (2497280480,"85e4a5b7b8ef0e48af0e8658f5aaab9c2324c76c1641493f4d1e25fce54b18b9")


def ollama_path():
    base=os.environ.get("OLLAMA_MODELS") or Path.home()/".ollama"/"models"
    path=Path(base).expanduser()/"blobs"/("sha256-"+OLLAMA[1])
    if not path.is_file():
        raise ValueError("missing Ollama qwen3:4b-instruct-2507-q4_K_M, check OLLAMA_MODELS")
    return path.resolve()


def _ollama_files(blob,root,tokenizer,download,pipeline):
    from types import SimpleNamespace
    from .qwen import prepare
    verify(blob,*OLLAMA,pipeline=pipeline)
    model=MODELS["qwen3"]
    path=tokenizer or root/"tokenizer.json"
    if not path.exists() and not tokenizer and download:
        prepare(root,SimpleNamespace(files={"tokenizer.json":model.tokenizer},base=model.base))
    if not path.is_file():
        raise ValueError("missing tokenizer.json, use --download to fetch just the tokenizer")
    verify(path,*model.tokenizer)
    return path


def _identity(paths):
    def key(s):
        return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns
    return tuple(key(p.stat()) for p in paths)


def _markers(log,offset,seen):
    # Never seek the file description shared with the running child.
    while True:
        chunk = os.pread(log.fileno(),65536,offset)
        end = chunk.rfind(b"\n")+1
        if not end:
            if len(chunk)==65536:
                offset+=len(chunk)
                continue
            return offset
        for line in chunk[:end].splitlines():
            if line.startswith((b"PMTILE ",b"PMPAIR ",b"PMSTRIPE ")):
                tag,*values=line.split()
                seen.add((tag,tuple(map(int,values))))
        offset+=end


@contextmanager
def resident(binary,root,size,mode,threads,limit,*,pipeline=False,tokenizer=None,
             download=False,min_available=None,ollama=False):
    """Call the yielded function serially. Context exit always terminates the child."""
    from tokenizers import Tokenizer
    from .resources import memory_available

    if mode not in MODES or not 1<=threads<=16 or not 1<=limit<=512:
        raise ValueError("invalid session mode, threads or token cap")
    if mode in STRIPE:
        require_pair(binary,ledger=mode=="stripe",stripe=True)
    args = flags(root.resolve(),size,mode,threads)
    if ollama:
        if size!="4B" or mode!="plain":
            raise ValueError("--ollama-4b requires 4B and plain or auto session mode")
        args[args.index("-m")+1]=str(ollama_path())
    paths = [Path(args[args.index(k)+1]) for k in ("-m","-md") if k in args]
    paths.append(tokenizer or root/"tokenizer.json")
    before = _identity(paths) if all(p.is_file() for p in paths) else None
    start = monotonic()
    path = (_ollama_files(paths[0],root,tokenizer,download,pipeline) if ollama else
            checkpoint(root,size,"-md" in args,tokenizer,download,pipeline=pipeline))
    tok = Tokenizer.from_file(str(path))
    verified = _identity(paths)
    if before is not None and before!=verified:
        raise ValueError("model files changed during verification")
    files = monotonic()-start
    if min_available is not None and memory_available()<min_available:
        raise ValueError("insufficient memory after verification")
    env,_,striped = _environment(mode if mode in STRIPE else "stock",None,False,False)
    seen = set()
    count = offset = 0
    with tempfile.TemporaryFile() as log, _server([str(binary.resolve()),*args],env,log) as request:
        def ask(text,emit,*,capture=None):
            nonlocal count,offset
            origin = monotonic() if count else start
            if not text.strip() or len(text)>65536:
                raise ValueError("expected a nonempty prompt up to 65536 characters")
            if verified!=_identity(paths):
                raise ValueError("model files changed, restart the session")
            prompt=MODELS["qwen3"].chat(text)
            if ollama:
                # Instruct-2507 has no reasoning preamble.
                prompt=prompt.removesuffix("<think>\n\n</think>\n\n")
            ids = tok.encode(prompt,add_special_tokens=False).ids
            if len(ids)+limit>1536:
                raise ValueError("prompt and reply must fit within 1536 tokens")
            if capture is not None:
                capture["input_ids"]=ids
            info = request(ids,limit,emit,capture=capture,origin=origin)
            offset = _markers(log,offset,seen)
            tiles = sorted([list(v) for k,v in seen if k==b"PMTILE"])
            pair = sorted(v[0] for k,v in seen if k==b"PMPAIR")
            if striped and len(ids)>=4 and not (tiles or any(k==b"PMSTRIPE" for k,v in seen)):
                raise ValueError("missing prompt kernel in session")
            if mode=="stripe" and info["tokens"]>2 and not pair:
                raise ValueError("missing pair kernel in session")
            if not striped and seen:
                raise ValueError("unexpected session kernel")
            if count:
                info["setup_s"]=0.
            count+=1
            info.update(index=count,mode=mode,reused=count>1,files_s=files if count==1 else 0.,
                        pipeline_verify=pipeline,session_tiles=tiles,session_pair_bits=pair,
                        elapsed_s=monotonic()-origin)
            for key in ("id","text"):
                first=info["first_"+key+"_s"]
                info["elapsed_to_"+key+"_s"]=None if first is None else info["request_offset_s"]+first
            return info
        yield ask


def _summary(stats):
    def duration(key):
        value=stats[key]
        return "none" if value is None else f"{value:.2f} s"
    state="reused" if stats["reused"] else "loaded"
    rate=stats.get("decode_tps")
    speed="" if rate is None else f" · {rate:.2f} tokens/s during decode"
    stop=" · limit reached" if stats["stop"]=="limit" else ""
    return (f'#{stats["index"]} {state} · first token {duration("elapsed_to_id_s")} · '
            f'first text {duration("elapsed_to_text_s")} · finish {duration("elapsed_s")} · '
            f'{stats["tokens"]} tokens{speed}{stop}')


def _display(piece):
    # Keep terminal control sequences out of an interactive model response.
    if sys.stdout.isatty():
        piece="".join(c for c in piece if c in "\n\t" or " "<=c<"\x7f" or c>"\x9f")
    print(piece,end="",flush=True)


def interactive(args):
    from .gguf_fit import estimate, threads
    from .resources import memory_available

    if (args.prompt is not None or args.workload or args.refresh_device or args.reserve_restart
            or args.profile_dir or args.mode not in ("auto",*MODES)):
        raise ValueError("session reads stdin, supports auto, plain, stock1, stripe and stripe-plain without profiles")
    def lines():
        while True:
            if sys.stdin.isatty():
                print("prompt > ",file=sys.stderr,end="",flush=True)
            line=sys.stdin.readline(65538)
            if not line:
                return
            line=line.rstrip("\n")
            if len(line)>65536:
                raise ValueError("session line exceeds 65536 characters")
            if line.strip():
                yield line

    prompts=lines()
    first=next(prompts,None)
    if first is None:
        return
    mode="plain" if args.mode=="auto" else args.mode
    draft=mode in ("stock1","stripe")
    available=memory_available()
    if args.ollama_4b:
        budget=OLLAMA[0]+(768<<20)
        fits=available>=budget
    else:
        plan=estimate(args.directory,args.size,available,args.tokens,args.tokenizer)
        budget=plan["with_draft_budget_bytes" if draft else "target_budget_bytes"]
        fits=plan["fits_pair" if draft else "fits_target"]
    if not fits:
        raise ValueError("insufficient headroom for this session, check gguf-fit")
    terminal=sys.stdin.isatty() and sys.stderr.isatty()
    message=(f"Verifying and loading the model · {mode} · independent prompts" if terminal else
             json.dumps(dict(session=mode,independent=True,ollama_4b=args.ollama_4b)))
    print(message,file=sys.stderr,flush=True)
    with resident(args.binary,args.directory,args.size,mode,args.threads or threads(),args.tokens,
                  pipeline=args.pipeline_verify,tokenizer=args.tokenizer,download=args.download,
                  min_available=budget,ollama=args.ollama_4b) as ask:
        text=first
        while text is not None:
            stats=ask(text,_display)
            print(flush=True)
            print(_summary(stats) if terminal else json.dumps(stats),file=sys.stderr,flush=True)
            text=next(prompts,None)
