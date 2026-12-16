"""Verify the three fixed Ergo experiments and rebuild the public comparison."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from pagemoe.__main__ import ergo_traffic
from . import shared, attention_cache

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT/"docs/common.json"
RUNS = {
    "shared": (49691422995,153065840866,"854957333eb71766ff1a77c71ff3e3eee00785b0",
               "c581ce5c9d0b5255ce7c298e2e15e3783f94d12cc07b5b7f271413f6abe08d8b"),
    "attention": (49691704124,153066800197,"3c264a7734194ea6759fcd0b20cb2eca52e335c0",
                  "cede5771cd6f7cf0b341b4686ad85c8aa12f93cf8755a99bb68b3fcc46ba4000"),
    "followup": (49692071758,153068032281,"76f480110a4fc3865f5bd700440b56331fdc3e90",
                 "abb1c07dc20ee0e9cc9d65b32b674d3c0f1a27487711c4c7c21e98bb50fa2601"),
}


def verify(job, run, commit, checksum, filename):
    path = "repos/rudycelekli/pagemoe/actions/jobs/"+str(job)
    job_info = json.loads(subprocess.check_output(["gh","api",path],timeout=60))
    if (job_info["run_id"]!=run or job_info["head_sha"]!=commit
            or job_info["conclusion"]!="success"):
        raise ValueError("job provenance")
    log = subprocess.check_output(["gh","api",path+"/logs"],timeout=90).decode()
    if re.findall(r"\b([a-f0-9]{64})  \S+/"+re.escape(filename),log)!=[checksum]:
        raise ValueError("job checksum")


def report(online=False):
    d = {"traffic":ergo_traffic()}
    for key,(run,job,commit,checksum) in RUNS.items():
        raw = (ROOT/"results"/("ergo-"+key+".json")).read_bytes()
        if sha256(raw).hexdigest()!=checksum:
            raise ValueError("unexpected artifact digest")
        data=json.loads(raw)
        attention=key=="attention"
        if online:
            verify(job,run,commit,checksum,"attention.json" if attention else "measurements.json")
        if attention:
            summary=attention_cache.summarize(data)
        else:
            if bool(data.get("followup"))!=(key=="followup"):
                raise ValueError("wrong protocol")
            if key=="shared":
                previous=data
            else:
                if previous["checkpoint_slice"]!=data["checkpoint_slice"]:
                    raise ValueError("different weights")
                # Each runner regenerated the public prefixes. Disclose the
                # discrepancy and forbid pooling their timings.
                d["same_input_bits"]=previous["inputs"]==data["inputs"]
            summary=shared.summary(data)
            for group, methods in summary.items():
                cases=["union"] if group=="batch" else list(shared.CASES)
                for method,entry in methods.items():
                    rows=[r for k in cases for r in data["runs"][k]["trials"][method][1:]]
                    for field in ["skipped","reused"]:
                        entry[field+"_mib"]=sum(r[field] for r in rows)/len(rows)/shared.MIB
        d[key]=dict(run=run,job=job,summary=summary)
    return d


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write",action="store_true")
    p.add_argument("--verify-jobs",action="store_true")
    a=p.parse_args()
    output=report(a.verify_jobs)
    if a.write:
        FILE.write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    elif output!=json.loads(FILE.read_text()):
        raise ValueError("stale dashboard")
    print("Verified",len(RUNS),"Ergo records")
