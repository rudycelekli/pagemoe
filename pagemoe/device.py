"""One isolated, public calibration request. Only scalar timings persist."""
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import tempfile
import time

from .gguf import MODELS_GGUF, flags, serve

WIDTHS = (0,1,2,4,8)
PROBE = ("Write a detailed guide to organizing a bookshelf by topic. Include twelve numbered "
         "steps, each with a sentence explaining why it helps. Begin with the first step.")
TTL = 7*86400


def identify(binary,size,threads):
    import psutil
    from .gguf_fit import threads as available
    h = hashlib.sha256()
    with binary.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    cpu = platform.processor()
    try:
        cpu = next(line for line in Path("/proc/cpuinfo").read_text().splitlines()
                   if line.startswith("model name"))
    except (OSError,StopIteration):
        if platform.system()=="Darwin":
            import subprocess
            cpu = subprocess.check_output(["/usr/sbin/sysctl","-n","machdep.cpu.brand_string"],text=True).strip()
    parts = [platform.system(),platform.release(),platform.machine(),cpu,os.cpu_count(),
             psutil.virtual_memory().total,available(),threads,MODELS_GGUF[size][-1],h.hexdigest()]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def prices(trace):
    if len(trace)!=26 or trace[0][:2]!=[1,0]:
        raise ValueError("incomplete device calibration")
    buckets = {w:[] for w in WIDTHS}
    for i,(pos,elapsed,width) in enumerate(trace):
        expected = WIDTHS[(i%5+2*(i//5))%5] if i<25 else 0
        if width!=expected:
            raise ValueError("incorrect probe schedule")
        if i:
            prev,_,w = trace[i-1]
            if not 1<=pos-prev<=w+1 or not 1<=elapsed<=600000000:
                raise ValueError("invalid probe transition")
            buckets[w].append(elapsed)
    return [statistics.median(buckets[w]) for w in WIDTHS]


def calibrate(binary,root,size,threads,tok):
    from .adapters import MODELS
    ids = tok.encode(MODELS["qwen3"].chat(PROBE),add_special_tokens=False).ids
    cmd = [str(binary.resolve()), *flags(root.resolve(),size,"probe",threads)]
    trace = dict(ids=[],token_ms=[])
    result = serve(cmd,"probe",ids,48,lambda _:None,capture=trace)
    profile = dict(version=1,device=identify(binary,size,threads),created=int(time.time()),
                   prices_us=prices(trace["probe"]))
    return profile,dict(probe=trace["probe"],setup_s=result["setup_s"],request_s=result["request_s"])


def save(root,profile):
    path = root/(".pagemoe-"+profile["device"]+".json")
    with tempfile.NamedTemporaryFile(dir=root,mode="w",delete=False) as f:
        try:
            json.dump(profile,f,allow_nan=False)
            f.flush()
            os.replace(f.name,path)
        finally:
            Path(f.name).unlink(missing_ok=True)
    return path


def load(root,binary,size,threads):
    if not root.is_dir() or not any(root.glob(".pagemoe-*.json")):
        return None
    key = identify(binary,size,threads)
    path = root/(".pagemoe-"+key+".json")
    try:
        with path.open() as f:
            obj=json.loads(f.read(4097))
        if (obj["version"]==1 and obj["device"]==key and type(obj["created"]) is int
                and 0<=time.time()-obj["created"]<TTL and isinstance(obj["prices_us"],list)
                and len(obj["prices_us"])==5 and all(type(v) is int and 1<=v<=600000000 for v in obj["prices_us"])):
            return obj["prices_us"]
    except (OSError,ValueError,KeyError,TypeError):
        pass
    return None
