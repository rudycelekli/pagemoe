"""Public regression prompt set for the first routed layer."""

from .prefix import IDS

CASES = {
    "compiler": IDS,
    "python": [
        2,
        1426,
        224117,
        251343,
        251321,
        1353,
        108,
        141,
        592,
        548,
        969,
        251316,
        251353,
        251348,
        108,
        145,
        918,
        548,
        108,
        141,
        918,
    ],
    "math": [
        2,
        58673,
        251316,
        251380,
        806,
        567,
        251353,
        251393,
        988,
        251316,
        251346,
        251405,
        251342,
        2655,
        728,
        2655,
        251334,
        108,
    ],
    "spanish": [2, 252665, 54811, 649, 6835, 725, 119393, 251458, 5191, 251434],
    "story": [2, 1120, 8131, 10069, 683, 508, 7998, 24446, 960, 3668, 1661, 251334],
}


def benchmark(x, idx, n, journal, trials=5):
    import json
    import platform
    import tempfile
    import time
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    from .core import norm, relu2
    from .pages import Pages, dense
    from .storage import REV, amazon

    key = "layers.1.feed_forward."
    mx = amazon(3)
    rows = []

    def load(expert):
        return [
            mx.get(key + suffix, int(expert))
            for suffix in (
                "up_proj",
                "up_proj_scale",
                "down_proj",
                "down_proj_scale",
                "expert_output_norm.scale",
            )
        ]

    experts = sorted(set(idx.ravel().tolist()))
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = [pool.submit(load, e) for e in experts[:2]]
        for j, expert in enumerate(experts):
            up, us, down, ds, weight = pending.pop(0).result()
            if j + 2 < len(experts):
                pending.append(pool.submit(load, experts[j + 2]))
            with tempfile.TemporaryFile(buffering=0) as f, tempfile.TemporaryFile(buffering=0) as src:
                for arr in (down, ds):
                    if src.write(arr) != arr.nbytes:
                        raise OSError("incomplete baseline")
                t = time.perf_counter()
                pages = Pages(f, down, ds)
                pack_ms = 1000 * (time.perf_counter() - t)
                for pos in np.flatnonzero(np.any(idx == expert, axis=1)):
                    prompt = list(CASES)[pos]
                    h = relu2(dense(x[pos : pos + 1], up, us))
                    expected = norm(dense(h, down, ds), weight)
                    if not np.isfinite(expected).all():
                        raise ArithmeticError("invalid reference")

                    def original():
                        src.seek(0)
                        p = np.frombuffer(src.read(down.nbytes), "u1").reshape(down.shape)
                        s = np.frombuffer(src.read(ds.nbytes), "u1").reshape(ds.shape)
                        return dense(h, p, s, native=True), dict(bytes=pages.size, requests=2)

                    funcs = {"dense_c": original, "paged_c": lambda: pages.apply(h, native=True)}
                    methods = {k: dict(ms=[]) for k in funcs}
                    for r in range(trials + 1):
                        for k in list(funcs) if (r + j) % 2 else reversed(funcs):
                            t = time.perf_counter()
                            y, stats = funcs[k]()
                            ms = 1000 * (time.perf_counter() - t)
                            a = norm(y, weight)
                            np.testing.assert_allclose(
                                a, expected, rtol=2e-5, atol=2e-4, equal_nan=False
                            )
                            if r:
                                methods[k]["ms"].append(round(ms, 4))
                            methods[k].update(
                                stats, max_abs_error=float(np.max(np.abs(a - expected)))
                            )
                    row = dict(
                        prompt=prompt,
                        expert=expert,
                        active=np.flatnonzero(h[0]).tolist(),
                        pack_ms=round(pack_ms, 3),
                        methods=methods,
                    )
                    rows.append(row)
                    print(json.dumps(row), file=journal, flush=True)
    return dict(
        cases=CASES,
        layer=1,
        revision=REV,
        platform=platform.machine(),
        numpy=np.__version__,
        python=platform.python_version(),
        prefix_bytes=int(n),
        expert_bytes=mx.bytes,
        rows=rows,
    )


def main():
    import argparse
    import json

    import numpy as np

    from .prefix import prefix

    parser = argparse.ArgumentParser(
        description="Recompute the five-prompt experiment (~3 GB of range reads)"
    )
    parser.add_argument("--fetch", action="store_true", required=True)
    parser.add_argument("--journal", required=True)
    args = parser.parse_args()
    from . import _cpu

    if not hasattr(_cpu, "project"):
        parser.error("build the CPU extension before fetching weights")
    with open(args.journal, "x") as f:
        x, i, n = prefix(list(CASES.values()))
        ends = np.cumsum([len(v) for v in CASES.values()]) - 1
        print(json.dumps(benchmark(x[ends], i[ends], n, f), indent=2))


if __name__ == "__main__":
    main()
