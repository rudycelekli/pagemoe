"""Offline admission estimates for the pinned, single-slot CPU GGUF adapter."""
from pathlib import Path
from types import SimpleNamespace

from .adaptive import cpu_limit
from .gguf import GGUF, MODELS, MODELS_GGUF, gguf_name
from .resources import MIB, memory_available, storage


def threads():
    n = min(cpu_limit(),4)
    try:
        quota,period = map(int,Path("/sys/fs/cgroup/cpu.max").read_text().split())
        if quota>0 and period>0:
            n = min(n,max(1,quota//period))
    except (OSError,ValueError):
        pass
    return n


def estimate(root,size,available,tokens=512,tokenizer=None):
    """Only count the missing disk bytes. Runtime memory counts cached weights too."""
    item = MODELS_GGUF[size]
    files = {gguf_name(item):item[-2:]}
    if tokenizer is None:
        files["tokenizer.json"] = MODELS["qwen3"].tokenizer
    else:
        path = Path(tokenizer)
        if not path.is_file() or path.stat().st_size != MODELS["qwen3"].tokenizer[0]:
            raise ValueError("missing or wrong-size tokenizer")
    plain = storage(root,SimpleNamespace(files=files))
    draft = GGUF[1]
    files[gguf_name(draft)] = draft[-2:]
    pair = storage(root,SimpleNamespace(files=files))
    # Fixed planning margins for the 1,536-token context, scratch, tokenizer,
    # and runtime. No prediction of file-cache pressure or exact peak RSS.
    base = item[3]+768*MIB
    both = base+draft[3]+256*MIB
    if not plain["fits_disk"]:
        mode,reason = None,"Check file sizes and free space"
    elif available<base:
        mode,reason = None,"Below target headroom estimate. Consider a smaller model or native windowed reads"
    elif tokens<64:
        mode,reason = "plain","Short request. Skip draft startup"
    elif available<both or not pair["fits_disk"]:
        mode,reason = "plain","Reserve the remaining memory and disk for the target"
    elif not (root/gguf_name(draft)).is_file():
        mode,reason = "plain","No cached drafter. Auto never initiates an extra model download"
    else:
        mode,reason = "pulse","Both models fit the estimate. Measure speculation during this request"
    return dict(size=size,quant=item[1],target_bytes=item[3],target_download_bytes=plain["missing_bytes"],
                with_draft_download_bytes=pair["missing_bytes"],disk_free_bytes=plain["free_bytes"],
                invalid_files=pair["invalid_files"],target_budget_bytes=base,with_draft_budget_bytes=both,
                fits_target=available>=base and plain["fits_disk"],
                fits_pair=available>=both and pair["fits_disk"],mode=mode,reason=reason)


def plan(root):
    available = memory_available()
    return dict(available_bytes=available,threads=threads(),estimated=True,
                forecasts=[estimate(root,s,available) for s in ("4B","14B","32B-Q2","32B")])


def display(report):
    rows=report["forecasts"]
    print(f"Available RAM {report['available_bytes']/2**30:.2f} GiB    Free disk {rows[0]['disk_free_bytes']/2**30:.2f} GiB    Auto threads {report['threads']}")
    print("Model     Format    Download    RAM target   With draft   Auto")
    for r in rows:
        label = r["mode"] or ("check files" if r["invalid_files"] else
                "low RAM" if r["target_budget_bytes"]>report["available_bytes"] else "low disk")
        print(f"{r['size']:9} {r['quant']:8}  {r['target_download_bytes']/1e9:5.2f} GB    "
              f"{r['target_budget_bytes']/2**30:5.2f} GiB    {r['with_draft_budget_bytes']/2**30:5.2f} GiB   {label}")
    print("Estimates before any matching device profile. Download excludes the optional draft. Auto uses a matching profile first for 64+ tokens.")
    print("Optional neural drafting requires a cached draft.")
