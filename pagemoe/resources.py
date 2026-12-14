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
    if isinstance(root, SplitCache):
        return root.info
    root = Path(root)
    _, free = volume(root)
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
        if isinstance(root, SplitCache):
            raise ValueError("no safe layout for whole checkpoint files across these drives")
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
                fits_fetch=spec.weight_bytes+1536*MIB <= available,
                kv_bytes_per_token=spec.kv_bytes, fits_estimated_cache=spec.weight_bytes < available)


def distribute(files, primary_free, secondary_free):
    """Exhaust the small set of allocations. Minimize bytes on the second drive."""
    from itertools import product

    capacity = (max(0, primary_free-RESERVE), max(0, secondary_free-RESERVE))
    best = None
    for choices in product((0, 1), repeat=len(files)):
        totals = [0, 0]
        for index, size in zip(choices, files.values()):
            totals[index] += size
        if all(a <= b for a, b in zip(totals, capacity)) and (best is None or totals[1] < best[0]):
            best = totals[1], dict(zip(files, choices))
    return None if best is None else best[1]


def volume(path):
    path = path.resolve()
    while not path.exists():
        path = path.parent
    if not path.is_dir():
        raise ValueError("cache parent is not a directory")
    return path.stat().st_dev, shutil.disk_usage(path).free


class SplitCache:
    """Explicit cache roots. No symlinks or relocation of existing files."""

    def __init__(self, primary, secondary, spec):
        self.roots = (Path(primary), Path(secondary))
        main, spill = self.roots
        if not spill.parent.is_dir():
            raise ValueError("the --spill directory must already exist")
        dev, free = volume(main)
        extra_dev, extra = volume(spill)
        if dev == extra_dev:
            raise ValueError("--spill must be on a different filesystem from --cache")
        self.placement = {}
        missing = {}
        for name, (size, _) in spec.files.items():
            for i, root in enumerate(self.roots):
                path = root/name
                if path.exists():
                    if not path.is_file() or path.stat().st_size != size:
                        raise ValueError(f"unexpected size for {name}, choose another cache")
                    self.placement[name] = i
                    break
            else:
                missing[name] = size
        assigned = distribute(missing, free, extra)
        if assigned is not None:
            self.placement.update(assigned)
        self.info = dict(free_bytes=free, spill_free_bytes=extra, missing_bytes=sum(missing.values()),
                         invalid_files=[], reserve_bytes=RESERVE, fits_disk=assigned is not None,
                         spill_files=[n for n, i in self.placement.items() if i == 1])

    def __truediv__(self, name):
        return self.roots[self.placement[name]] / name


def local_file(root, name):
    return root/name if isinstance(root, SplitCache) else Path(root)/name


class ResourcePolicy:
    """Resize the packed-weight buffer between passes. Never change a live tile."""

    def __init__(self, spec):
        self.spec = spec
        self.available = memory_available()
        if self.available < 256*MIB:
            raise ValueError("less than 256 MiB estimated available memory, close other apps and retry")
        self.mib, self.tile = settings(self.available, spec.weight_bytes)
        self.changes = 0
        self.last = 0

    def refresh(self, window, request=False):
        import time

        now = time.monotonic()
        if not request and now-self.last < 1:
            return
        self.last = now
        self.available = memory_available()
        mib, tile = settings(self.available, self.spec.weight_bytes)
        # Grow only before a new request to avoid oscillation within a reply.
        if mib < self.mib or (request and mib > self.mib):
            window.resize(mib)
            self.mib = mib
            self.changes += 1
        if request:
            self.tile = tile

    def stats(self):
        return dict(available_bytes=self.available, window_mib=self.mib,
                    tile=self.tile, window_changes=self.changes)


def fit_table(reports):
    """Human-readable estimates. Always keep availability and file sizes distinct."""
    lines = ["Model            Download    Disk      RAM fetch   Window    Tile"]
    for key, info in reports.items():
        disk = "invalid" if info["invalid_files"] else "fits" if info["fits_disk"] else "short"
        ram = "possible" if info["fits_fetch"] else "avoid"
        lines.append(f"{key:15} {info['missing_bytes']/1e9:6.2f} GB   {disk:8}  {ram:10} "
                     f"{info['window_mib']:2d} MiB    {info['tile']:2d}")
    first = next(iter(reports.values()))
    lines.append(f"Available RAM {first['available_bytes']/2**30:.2f} GiB · free disk {first['free_bytes']/2**30:.2f} GiB"
                 + (f" · second drive {first['spill_free_bytes']/2**30:.2f} GiB" if 'spill_free_bytes' in first else ''))
    lines.append("Disk includes a 512 MiB reserve for each drive receiving files. Download excludes existing files.")
    lines.append("RAM fetch estimates --fetch, which keeps all weights in RAM. Use --cache and --auto for streaming.")
    if first["available_bytes"] < 256*MIB:
        lines.append("Auto mode requires at least 256 MiB estimated available RAM to start.")
    return "\n".join(lines)
