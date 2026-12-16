"""Replay one real shared expert, counting file payload and read calls independently."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np

from pagemoe.common import CommonWeights
from pagemoe.core import norm, relu2
from pagemoe.engine import Ergo
from pagemoe.storage import REV, Shard
from pagemoe.suite import CASES
from .experts import KEY, digest, routes

MIB = 1 << 20
POLICIES = {
    "dense": None,
    "raw": dict(limit=64*MIB, packed=False),
    "packed": dict(limit=64*MIB),
    "one": dict(reads=1),
    "sixteen": dict(reads=16),
    "wide": dict(reads=128),
    "runs": dict(reads=0),
    "combined": dict(limit=64*MIB, reads=16),
}


FOLLOWUP = {key: POLICIES[key] for key in ("dense","raw","packed","wide","combined","runs")}
FOLLOWUP.update(raw128=dict(limit=64*MIB,packed=False,reads=128),
                packed128=dict(limit=64*MIB,reads=128))


class Counted(Shard):
    calls = 0

    def read(self, start, size):
        self.calls += 1
        return super().read(start, size)


def sha(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def replay(shard, x, scale, methods):
    policies = {k: CommonWeights(**v) if v else None for k,v in methods.items()}
    trials = {k: [] for k in policies}
    weights = SimpleNamespace(shard=lambda name: shard)
    model = SimpleNamespace(weights=weights)
    order = list(policies)
    ref = None
    for lap in range(7):
        for name in order:
            common = policies[name]
            model.common = common
            before, calls = shard.bytes, shard.calls
            reused, skipped = (common.reused, common.skipped) if common else (0, 0)
            start = perf_counter_ns()
            h = relu2(Ergo.project(model, x, KEY+"shared_up_proj", False))
            middle = perf_counter_ns()
            y = norm(Ergo.project(model, h, KEY+"shared_down_proj", False), scale)
            end = perf_counter_ns()
            if not np.isfinite(y).all() or not np.isfinite(h).all():
                raise ValueError("nonfinite output")
            if ref is None:
                ref = h, y
            if h.tobytes()!=ref[0].tobytes() or y.tobytes()!=ref[1].tobytes():
                raise ValueError("changed bits for "+name)
            row = dict(lap=lap, ns=end-start, up_ns=middle-start,
                       payload=shard.bytes-before, reads=shard.calls-calls,
                       reused=common.reused-reused if common else 0,
                       skipped=common.skipped-skipped if common else 0,
                       held=common.used if common else 0, output=sha(y))
            if row["payload"]+row["reused"]+row["skipped"]!=256*MIB:
                raise ValueError("lost bytes")
            trials[name].append(row)
        order = order[1:] + order[:1]
    active = np.flatnonzero(np.any(ref[0]!=0,axis=0))
    return dict(active=len(active), activation=sha(ref[0]), output=sha(ref[1]), trials=trials)


def report(folder, followup=False):
    x, _, _ = routes(folder)
    path = folder / "shared.safetensors"
    shard = Counted(path)
    scale = shard.get(KEY+"shared_expert_output_norm.scale")
    runs = {}
    for name, v in [*((key,x[i:i+1]) for i,key in enumerate(CASES)), ("union",x)]:
        runs[name] = replay(shard,v,scale,FOLLOWUP if followup else POLICIES)
        print("replayed", name, runs[name]["active"], flush=True)
    return dict(followup=followup, revision=REV, checkpoint_slice=digest(path), inputs=sha(x), machine=platform.machine(),
                system=platform.system(), numpy=np.__version__, python=platform.python_version(), runs=runs)


def summary(data):
    if data["revision"]!=REV or set(data["runs"])!={*CASES,"union"}:
        raise ValueError("unexpected source")
    methods = FOLLOWUP if data.get("followup") else POLICIES
    for result in data["runs"].values():
        if set(result["trials"])!=set(methods) or not 0<=result["active"]<=8192:
            raise ValueError("incomplete cases")
        for key, spec in methods.items():
            samples=result["trials"][key]
            if [r["lap"] for r in samples]!=list(range(7)):
                raise ValueError("missing repeat")
            for r in samples:
                limit=(spec or {}).get("limit",0)
                cap=(spec or {}).get("reads")
                if (any(type(r[k]) is not int or r[k]<0 for k in
                        ("payload","reads","held","skipped","reused","ns","up_ns"))
                        or r["output"]!=result["output"] or not 0<r["up_ns"]<r["ns"]
                        or r["payload"]+r["reused"]+r["skipped"]!=256*MIB or r["held"]>limit
                        or (r["lap"]==0 and r["reused"]) or r["reused"]>r["held"]*4/3
                        or (cap is None and r["skipped"]) or (cap and r["reads"]>4+4*cap)
                        or (cap==0 and r["skipped"]!=(8192-result["active"])*16384)):
                    raise ValueError("invalid measurement")
            if len({(r["payload"],r["reads"],r["held"]) for r in samples[1:]})!=1:
                raise ValueError("unstable scan")
    out={}
    for group, cases in (("single", list(CASES)), ("batch", ["union"])):
        out[group]={}
        for key in methods:
            samples=[data["runs"][case]["trials"][key] for case in cases]
            first=[s[0] for s in samples]
            warm=[r for s in samples for r in s[1:]]
            out[group][key]=dict(
                first_ms=median(r["ns"] for r in first)/1e6,
                warm_ms=median(r["ns"] for r in warm)/1e6,
                all_ms=sum(r["ns"] for r in first+warm)/1e6,
                mean_held_mib=sum(r["held"] for r in first)/len(first)/MIB,
                mean_warm_mib=sum(r["payload"] for r in warm)/len(warm)/MIB,
                mean_warm_reads=sum(r["reads"] for r in warm)/len(warm))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--directory",type=Path)
    p.add_argument("--followup",action="store_true")
    p.add_argument("--record",type=Path,default=Path("results/ergo-shared.json"))
    a=p.parse_args()
    if a.directory:
        d=report(a.directory,a.followup)
        summary(d)
        with a.record.open("x") as f:
            json.dump(d,f,separators=(",",":"),allow_nan=False)
            f.write("\n")
    print(json.dumps(summary(json.loads(a.record.read_text())),indent=2))
