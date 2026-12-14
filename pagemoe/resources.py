"""Local storage preflight and conservative resource estimates for dense decoding."""
import shutil
from pathlib import Path

MIB = 1 << 20
RESERVE = 512 * MIB


def memory_available():
    import psutil

    available = psutil.virtual_memory().available
    # On Linux, host MemAvailable can exceed a container's remaining allowance.
    group = Path("/sys/fs/cgroup")
    try:
        maximum = int((group/"memory.max").read_text())
        current = int((group/"memory.current").read_text())
        stats = dict(line.split() for line in (group/"memory.stat").read_text().splitlines())
        available = min(available, max(0, maximum-current+int(stats.get("inactive_file", 0))))
    except (OSError, ValueError):
        pass
    return int(available)


def storage(root, spec):
    root = Path(root)
    parent = root.resolve()
    while not parent.exists():
        parent = parent.parent
    free = shutil.disk_usage(parent).free
    missing = 0
    invalid = []
    for name, (size, _) in spec.files.items():
        path = root / name
        if not path.exists():
            missing += size
        elif not path.is_file() or path.stat().st_size != size:
            invalid.append(name)
    return dict(free_bytes=free, missing_bytes=missing, invalid_files=invalid,
                reserve_bytes=RESERVE, fits_disk=not invalid and (not missing or missing+RESERVE <= free))


def preflight(root, spec):
    info = storage(root, spec)
    if info["invalid_files"]:
        raise ValueError("unexpected local file size, choose another cache: " + ", ".join(info["invalid_files"]))
    if not info["fits_disk"]:
        raise ValueError(f"need {info['missing_bytes']/2**30:.2f} GiB plus 512 MiB reserve, "
                         f"only {info['free_bytes']/2**30:.2f} GiB free. Choose another --cache")


def settings(available, weight_bytes):
    # A larger tile reads fewer blocks when a model is unlikely to stay in cache.
    # Retain headroom for the tokenizer, the OS and in-flight activations.
    if available < 512*MIB:
        return 1, 8
    if available < 1024*MIB:
        return 2, 16
    if available < 2048*MIB:
        return 4, 32
    return (16, 64) if weight_bytes > available//2 else (8, 32)


def plan(root, spec, available=None):
    if available is None:
        available = memory_available()
    window, tile = settings(available, spec.weight_bytes)
    return dict(**storage(root, spec), available_bytes=available, weight_bytes=spec.weight_bytes,
                shards=len(spec.weight_files), window_mib=window, tile=tile,
                kv_bytes_per_token=spec.kv_bytes, fits_estimated_cache=spec.weight_bytes < available)
