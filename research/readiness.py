"""PageMoE milestone ledger. Read-only by default. Keep prior decisions in Git."""
import argparse
import hashlib
import json
from pathlib import Path

from research.relay_report import COMPONENT,PANEL,RUNS,summary,TASKS
from research.pulse import RAM

ROOT=Path(__file__).resolve().parents[1]
PIN="a0fc66414e323a8719dee87d60079330cccf0af7ad7cc777c79826ba8439028c"
RUBRIC=ROOT/"research/readiness-v1.json"
CHECKPOINT=ROOT/"research/readiness-relay.json"
DATA=ROOT/"docs/relay.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rubric():
    if digest(RUBRIC)!=PIN:
        raise ValueError("rubric changed, issue a separate version")
    return json.loads(RUBRIC.read_text())


def gates(db):
    if db.get("local") is not False or len(db["studies"])!=6:
        raise ValueError("cannot grade an incomplete or local trial")
    seen=set()
    jobs=set()
    for g in db["studies"]:
        h=g["host"]
        key=h["size"],h["task"]
        secondary=h["task"]=="trail"
        if (key in seen or h["job"] in jobs or h["run"]!=(COMPONENT if secondary else PANEL)
                or len(g["rows"])!=(10 if secondary else 12)):
            raise ValueError("incorrect panel")
        seen.add(key)
        jobs.add(h["job"])
    if seen!={(s,t) for s in RAM for t in TASKS}:
        raise ValueError("missing cell")
    for g in db["studies"]:
        for r in g["rows"]:
            if not r["digest"] in db["reviews"] or not db["reviews"][r["digest"]]["note"].strip():
                raise ValueError("missing review")
            if r["mode"]=="relay" and (not r.get("relay") or not r.get("audit")):
                raise ValueError("missing controller audit")
    metrics=summary(db)
    best=metrics["panel"]["best"]
    bulk=metrics["components"]["bulk"]
    return dict(joint=best["strict"]==4,mechanism=bulk["strict"]==2,
                prospective=best["n"]==8 and bulk["n"]==4 and len(jobs)==6)


def decision(db,evidence):
    spec=rubric()
    passed=gates(db)
    if set(evidence)!=set(passed):
        raise ValueError("unexpected evidence keys")
    for proof in evidence.values():
        if proof and (not isinstance(proof,dict) or not proof.get("reason","").strip()
                or not proof.get("files") or any(not (ROOT/f).is_file() for f in proof["files"])):
            raise ValueError("invalid evidence")
    tracks={}
    for name,v in spec["tracks"].items():
        base=v["reference_score"]
        score=base
        next_gate=None
        for value,key,rule in v["milestones"]:
            if key not in passed or not passed[key] or not evidence[key]:
                next_gate=rule
                break
            score=value
        tracks[name]=dict(reference=base,score=score,next=next_gate)
    return dict(version=spec["version"],rubric_sha256=PIN,reference=spec["reference"],
                measurement_gates=passed,evidence=evidence,tracks=tracks)


def snapshot(db):
    if db!=json.loads(DATA.read_text()):
        raise ValueError("report differs from snapshot")
    files=["research/relay.md","research/relay-method.md","research/relay_audit.py",
           "research/relay-plan.md","research/relay-components-plan.md","docs/relay.json"]
    files.append("research/relay-review.json")
    report=decision(db,json.loads((ROOT/files[-1]).read_text()))
    for proof in report["evidence"].values():
        if proof and not set(proof["files"])<=set(files):
            raise ValueError("unbound evidence file")
    report["files"]={name:digest(ROOT/name) for name in files}
    report["jobs"]={str(k):v for k,v in RUNS.items()}
    return report


def main():
    from research.relay_report import process,remote
    from tokenizers import Tokenizer
    from pagemoe.adapters import MODELS
    from pagemoe.gguf import verify
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer",type=Path,default=Path(".cache/gguf/tokenizer.json"))
    p.add_argument("--record",action="store_true",help="create an initial snapshot, never overwrite")
    a=p.parse_args()
    verify(a.tokenizer,*MODELS["qwen3"].tokenizer)
    data=json.loads(DATA.read_text())
    groups=remote(data["studies"]) if a.record else data["studies"]
    db=process(groups,Tokenizer.from_file(str(a.tokenizer)),data["reviews"])
    result=snapshot(db)
    if a.record:
        with CHECKPOINT.open("x") as f:
            json.dump(result,f,indent=2,ensure_ascii=False)
            f.write("\n")
    elif result!=json.loads(CHECKPOINT.read_text()):
        raise ValueError("stale snapshot")
    print(json.dumps(result["tracks"],indent=2))


if __name__=="__main__":
    main()
