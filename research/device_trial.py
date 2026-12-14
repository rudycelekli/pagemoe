"""CPU transfer study. Run once per model and fixed public task."""
import argparse
import json
from pathlib import Path
import platform
import time

from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.bench import timing
from pagemoe.device import calibrate, load, save
from pagemoe.gguf import checkpoint, flags, serve, MODELS_GGUF
from research.pulse import RAM
from research.replicate import digest

NOTICE = """We are moving the Saturday pottery workshop to the Willow building. Please use the garden entrance and follow the signs to the studio on the ground floor. The session begins at ten in the morning and ends at one in the afternoon.

All materials are included in your ticket. Bring an apron or wear clothes that can get a little messy. Lockers are available beside the stairs. A staff member will help you find a place to leave a bicycle.

If you are joining us for the first time, please arrive fifteen minutes early for a short introduction. Our volunteers will meet you at the blue counter in the Willow building and show you how to set up your table.

Finished pieces will be ready for collection in three weeks. We will send an email with collection hours and directions to the Willow building."""
MODULE = '''from collections import defaultdict


def index_orders(orders):
    """Group orders by region without changing their input order."""
    groups = defaultdict(list)
    for order in orders:
        region = order["region"]
        groups[region].append(order)
    return dict(groups)


def count_orders(orders):
    """Count orders in each region."""
    groups = index_orders(orders)
    return {region: len(records) for region, records in groups.items()}


def region_names(orders):
    """List region names in alphabetical order."""
    return sorted(index_orders(orders))


def first_order(orders, region):
    """Return the earliest record for the region or None."""
    groups = index_orders(orders)
    records = groups.get(region, [])
    if not records:
        return None
    return records[0]'''
TASKS = {
    "code": ("Write one Python function named first_unique(items) returning the first value that "
             "appears exactly once in a list of strings, or None if there is no such value. Handle "
             "empty strings and empty input. Do not change the input. Use two passes and a plain dict "
             "in expected linear time. Include a docstring, three working doctest examples covering "
             "a normal case, all duplicates and empty input, and helpful comments. Return only one "
             "fenced Python code block."),
    "writing": ("Write a friendly email inviting neighbors to a free book swap in the library courtyard "
                "on Sunday from 10 am to 2 pm. Anyone can take books without donating. People may bring "
                "up to five gently used books. If it rains the event moves to the reading room. Ask for "
                "volunteers to help arrange tables at 9 am. Contact is swap@example.com. Include a "
                "subject line, use 115 to 155 words, and do not invent other details. Return only the email."),
    "refactor": ("Rename the Python identifier groups to buckets everywhere in the module below. "
                 "Preserve all other characters, whitespace and blank lines. Return only the revised "
                 "module without markdown.\n\n"+MODULE),
    "revision": ("Update the notice below. Change Saturday to Sunday and every occurrence of Willow "
                 "to Cedar. Preserve all other words, punctuation and paragraph breaks. Output only the "
                 "complete revised notice.\n\n"+NOTICE),
}
EXPECTED = {"refactor":MODULE.replace("groups","buckets"),
            "revision":NOTICE.replace("Saturday","Sunday").replace("Willow","Cedar")}
CONTROLS = ("plain","stock1","stock2","lookup8","lookup24")
FIXED = [100000,165000,230000,360000,620000]


def order(task, repeat):
    modes = ["stock1","device","lookup24","plain","fixed","stock2","lookup8"]
    if task in EXPECTED:
        modes.append("paced")
    offset = list(TASKS).index(task)*2
    modes = modes[offset:]+modes[:offset]
    return modes[::-1] if repeat else modes


def trial(root,bins,size,task,mode,repeat,workers,tok,prices):
    ids = tok.encode(MODELS["qwen3"].chat(TASKS[task]),add_special_tokens=False).ids
    key = "upstream" if mode in CONTROLS else "metered"
    action = "device" if mode=="fixed" else mode
    cmd = [str(bins[key].resolve()), *flags(root.resolve(),size,action,workers)]
    capture = dict(ids=[],token_ms=[])
    pieces = []
    result = serve(cmd,"stock" if key=="upstream" else action,ids,512,pieces.append,
                   capture=capture,prices=[v*prices[0]//FIXED[0] for v in FIXED] if mode=="fixed" else prices)
    return dict(task=task,repeat=repeat,mode=mode,binary=key,size=size,threads=workers,input_ids=ids,
                output="".join(pieces),stop=result["stop"],load_s=result["setup_s"],**capture,
                **timing(capture["token_ms"],result["request_s"]*1000))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size",choices=RAM)
    p.add_argument("task",choices=TASKS)
    p.add_argument("--directory",type=Path,default=Path("models"))
    p.add_argument("--pair",type=Path,default=Path("backend"))
    p.add_argument("--threads",type=int,choices=range(1,17),default=4)
    p.add_argument("--constrained",action="store_true",help="require the registered Linux limits")
    args = p.parse_args()
    size,task,root = args.size,args.task,args.directory
    group = Path("/sys/fs/cgroup")
    host = dict(size=size,task=task,arch=platform.machine(),system=platform.system(),
                threads=args.threads,model_sha256=MODELS_GGUF[size][-1])
    if args.constrained:
        cpu = list(map(int,(group/"cpu.max").read_text().split()))
        memory = int((group/"memory.max").read_text())
        swap = int((group/"memory.swap.max").read_text())
        if cpu[0]!=cpu[1]*4 or memory!=RAM[size]<<30 or swap or args.threads!=4:
            p.error("unexpected CPU or memory allocation")
        host.update(cpu=cpu,memory=memory,swap=swap)
    else:
        from pagemoe.gguf_fit import estimate
        from pagemoe.resources import memory_available
        if not estimate(root,size,memory_available())["fits_pair"]:
            p.error("insufficient space for the controls")
    bins = {k:args.pair/k for k in ("upstream","metered")}
    hashes = {k:digest(v) for k,v in bins.items()}
    if len(set(hashes.values()))<2:
        p.error("need a trusted paired build")
    def record(tag,data):
        print(tag,json.dumps(data,separators=(",",":"),allow_nan=False),flush=True)
    record("HOST",dict(host,builds=hashes))
    tok = Tokenizer.from_file(str(checkpoint(root,size,True,None,False)))
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        start = time.monotonic()
        profile,measurement = calibrate(bins["metered"],root,size,args.threads,tok)
        save(Path(d),profile)
        prices = load(Path(d),bins["metered"],size,args.threads)
        if prices!=profile["prices_us"]:
            raise ValueError("profile round trip failed")
        record("CALIBRATION",dict(prices_us=prices,total_s=time.monotonic()-start,**measurement))
    for repeat in (0,1):
        for mode in order(task,repeat):
            print("Starting",mode,repeat,flush=True)
            row = trial(root,bins,size,task,mode,repeat,args.threads,tok,prices)
            record("REPLY",row)
    if args.constrained:
        print("PEAK",(group/"memory.peak").read_text(),flush=True)


if __name__=="__main__":
    main()
