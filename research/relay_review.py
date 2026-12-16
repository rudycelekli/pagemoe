"""Prepare a local second reading of the public Relay study. No network or score writes."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import secrets

from research.cpu_dashboard import DOCS

RULES={
    "gaps": "Require one fenced Python block, the specified function, nonmutation, correct bounds, "
            "expected linear time, no imports, complexity docstring, meaningful comment and all three "
            "correct literal asserts. Inspect only. Do not execute any code.",
    "museum": "Require the title, four ordered paragraphs, all facts and exact address, a friendly tone, "
              "120–220 whitespace words including the title, no invented amenities, fees, policies or "
              "hours, no bullets or signature. Individual paragraph lengths are guidance.",
    "trail": "Require the title, four ordered paragraphs, all facts and directions, exact address, "
             "125–205 whitespace words including the title, welcoming style and no invented or forbidden details."
}


def source(db):
    if db["local"] is not False:
        raise ValueError("only public study data")
    result={}
    for g in db["studies"]:
        for row in g["rows"]:
            task=row["task"]
            item=dict(prompt=db["prompts"][task],answer=row["output"],requirements=RULES[task])
            digest=sha256(row["output"].encode()).hexdigest()
            if digest!=row["digest"] or item!=result.setdefault(digest,item):
                raise ValueError("ambiguous digest")
    if not result or set(result)!=set(db["reviews"]):
        raise ValueError("incomplete source")
    return result


def packet(db):
    items=list(source(db).values())
    secrets.SystemRandom().shuffle(items)
    return [dict(item,verdict=None,reason="") for item in items]


def compare(db,items):
    remaining=source(db)
    changes=[]
    total=len(remaining)
    if type(items) is not list or len(items)!=total:
        raise ValueError("wrong packet size")
    for entry in items:
        if type(entry) is not dict or type(entry.get("answer")) is not str:
            raise ValueError("missing item")
        row=entry.copy()
        verdict=row.pop("verdict",None)
        reason=row.pop("reason",None)
        if type(verdict) is not bool or type(reason) is not str or not reason.strip():
            raise ValueError("each review needs a boolean verdict and a reason")
        digest=sha256(row["answer"].encode()).hexdigest()
        if remaining.pop(digest,None)!=row:
            raise ValueError("duplicate or changed item")
        if verdict!=db["reviews"][digest]["pass"]:
            changes.append(digest)
    return dict(distinct_answers=total,agreement=total-len(changes),disagreements=sorted(changes))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--prepare",type=Path)
    g.add_argument("--compare",type=Path)
    a=p.parse_args()
    db=json.loads((DOCS/"relay.json").read_text())
    if a.prepare:
        data=packet(db)
        with a.prepare.open("x",encoding="utf-8") as f:
            json.dump(data,f,indent=2,ensure_ascii=False)
            f.write("\n")
    else:
        print(json.dumps(compare(db,json.loads(a.compare.read_text())),indent=2))


if __name__=="__main__":
    main()
