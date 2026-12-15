"""Verify two-order CPU trials and derive all scores from the original records."""
import argparse
import ast
from copy import deepcopy
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile

from tokenizers import Tokenizer

from pagemoe.adapters import MODELS
from pagemoe.bench import timing
from pagemoe.pair_route import replay, charge_verification
from pagemoe.gguf import GGUF, MODELS_GGUF, verify
from research.cpu_dashboard import DOCS, standalone
from research.pair_trial import MODES, RAM, TASKS, order
from research.pulse_report import extract


def trial_log(path, run):
    checks = re.findall(r"(?m)^(?:\S+Z )?PAIRTEST q(\d+) 1024 exact outputs$", path.read_text())
    if checks != ["2","3","4","6"]*2:
        raise ValueError("missing kernel parity run")
    group = extract(path, run)
    group["host"]["parity_bits"] = list(map(int, checks))
    return group


def verify_jobs(data, tok):
    """Recollect the original jobs while GitHub retains them. No server execution."""
    studies = []
    with tempfile.TemporaryDirectory() as folder:
        for study in data["studies"] + ([data["repeat"]] if data["repeat"] else []):
            host = study["host"]
            job, run = int(host["job"]), int(host["run"])
            url = f"repos/rudycelekli/pagemoe/actions/jobs/{job}"
            meta = json.loads(subprocess.check_output(["gh", "api", url]))
            if meta["run_id"] != run or meta["conclusion"] != "success":
                raise ValueError("unexpected job")
            path = Path(folder)/f"{job}.log"
            path.write_bytes(subprocess.check_output(["gh", "api", url+"/logs"]))
            studies.append(trial_log(path, run))
    repeat = studies.pop() if data["repeat"] else None
    if process(studies, tok, data["reviews"], repeat=repeat) != data:
        raise ValueError("remote records differ")


def oracle(task, items):
    if not isinstance(items, list):
        raise ValueError("expected a literal list")
    kind = str if task == "unique" else int
    if any(type(x) is not kind for x in items):
        raise ValueError("invalid input type")
    if task == "streak":
        return max((len(list(g)) for _, g in itertools.groupby(items)), default=0)
    # Reverse insertion preserves first spelling. Restore first occurrence order.
    cleaned = [s.strip() for s in items if s.strip()]
    first = {s.casefold(): s for s in reversed(cleaned)}
    return [first[key] for key in dict.fromkeys(s.casefold() for s in cleaned)]


def assertions(task, text, *, coverage=None):
    """Check literal examples, never execute generated Python. Also require review."""
    name, arg = ("unique_tags", "tags") if task == "unique" else ("longest_run", "values")
    block = re.fullmatch(r"```python\s*\n(.+?)\n```", text.strip(), re.S)
    if not block:
        return []
    checks = []
    try:
        tree = ast.parse(block[1])
        function, = [f for f in tree.body if isinstance(f, ast.FunctionDef)]
        if (function.name != name or not ast.get_docstring(function)
                or [a.arg for a in function.args.args] != [arg]):
            return []
        for stmt in tree.body:
            if not isinstance(stmt, ast.Assert):
                continue
            expr = stmt.test
            if not (isinstance(expr, ast.Compare) and len(expr.ops) == 1 and isinstance(expr.ops[0], ast.Eq)):
                return []
            call = expr.left
            if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                    and call.func.id == name and len(call.args) == 1 and not call.keywords):
                return []
            items = ast.literal_eval(call.args[0])
            expected = ast.literal_eval(expr.comparators[0])
            result = oracle(task, items)
            if coverage is not None:
                if not items:
                    coverage.add("empty")
                elif task == "streak":
                    if min(items) < 0:
                        coverage.add("negative")
                    if len(list(next(itertools.groupby(reversed(items)))[1])) == result:
                        coverage.add("trailing")
                else:
                    if any(v.strip() != v for v in items):
                        coverage.add("whitespace")
                    if any(not v.isascii() and v.strip().casefold() == w.strip().casefold()
                           and v.strip() != w.strip() for v in items for w in items):
                        coverage.add("unicode")
            checks.append(type(expected) is type(result) and expected == result)
    except (ValueError, TypeError, SyntaxError, RecursionError, OverflowError):
        return []
    return checks


def validate_response(r, tok, host, prompts, *, patched, dispatched, reused=False):
    spec = MODELS["qwen3"]
    task, mode = host["task"], r["mode"]
    prompt = tok.encode(spec.chat(prompts[task]), add_special_tokens=False).ids
    ids, stop = r["ids"], r["stop"]
    if (r["task"] != task or r["size"] != host["size"] or r["threads"] != host["threads"]
            or r["input_ids"] != prompt or not 2 <= len(ids) <= 512
            or any(type(i) is not int or i < 0 for i in ids)
            or tok.decode(ids) != r["output"] or any(i in spec.eos for i in ids[:-1])
            or stop not in ("limit", "eos") or (stop == "limit" and (len(ids) != 512 or ids[-1] in spec.eos))):
        raise ValueError("invalid input, output or stop")
    s = r["server"]
    n = len(ids) + int(stop == "eos" and ids[-1] not in spec.eos)
    drafted, accepted = counts(r)
    if (s["predicted_n"] != n or n > 512 or s["prompt_n"] != len(prompt)
            or s.get("cache_n", 0) or type(drafted) is not int or type(accepted) is not int
            or not 0 <= accepted <= min(n, drafted) or (mode == "plain" and drafted)
            or ((mode in ("stock1", "stock2", "off") or dispatched) and not drafted)
            or r["binary"] != ("metered" if patched else "upstream")):
        raise ValueError("unexpected server counts or binary")
    bits = r.get("pair_bits", [])
    if (bool(bits) != dispatched or sorted(set(bits)) != bits
            or not set(bits) <= {2, 3, 4, 6}):
        raise ValueError("missing or unexpected pair dispatch")
    stamps, total = r["token_ms"], r["total_ms"]
    if (len(stamps) != len(ids) or stamps[-1] > total
            or not all(math.isfinite(v) and v > 0 for v in [*stamps, total])
            or not math.isfinite(r["load_s"]) or not (r["load_s"]==0 if reused else r["load_s"]>0)):
        raise ValueError("invalid clock")
    for key, value in timing(stamps, total).items():
        if not math.isclose(r[key], value, rel_tol=1e-8):
            raise ValueError("stale timing")
    r["max_gap_ms"] = max(b-a for a, b in zip(stamps, stamps[1:]))
    r["content_tokens"] = len(ids) - int(ids[-1] in spec.eos)
    r["eligible"] = stop == "eos" and 128 <= r["content_tokens"] <= 512
    r["digest"] = hashlib.sha256(r["output"].encode()).hexdigest()


def check(r, tok, host, reviews):
    task = host["task"]
    pair = r["mode"] == "pair"
    validate_response(r, tok, host, TASKS, patched=pair, dispatched=pair)
    review = reviews.get(r["digest"])
    if task in ("unique", "streak"):
        coverage = set()
        cases = r["assertions"] = assertions(task, r["output"], coverage=coverage)
        required = {"empty","whitespace","unicode"} if task == "unique" else {"empty","negative","trailing"}
        r["missing_cases"] = sorted(required - coverage)
        ok = len(cases) >= 3 and all(cases) and not r["missing_cases"]
    else:
        r["words"] = len(r["output"].split())
        contact = "bikes@example.org" if task == "clinic" else "billing@example.org"
        ok = 110 <= r["words"] <= 170 and contact in r["output"]
    r["correct"] = ok and review is not None and review["pass"] is True


def counts(row):
    s = row["server"]
    return s.get("draft_n", 0), s.get("draft_n_accepted", 0)


def compare(rows):
    repeats = []
    reference = None
    for i in range(2):
        by = {r["mode"]: r for r in rows if r["repeat"] == i}
        def elapsed(mode):
            return by[mode]["total_ms"]
        spec = min(MODES[1:-1], key=elapsed)
        best = min(("plain", spec), key=elapsed)
        pair, control = by["pair"], by["stock1"]
        reference = reference or pair["ids"]
        required = [pair, control, by["plain"], by[spec]]
        same = all(r["ids"] == reference for r in required)
        matched = (pair["ids"] == control["ids"] and pair["stop"] == control["stop"]
                   and counts(pair) == counts(control))
        valid = all(r["eligible"] and r["correct"] for r in required)
        repeats.append(dict(spec=spec, best=best, same=same, valid=valid, matched=matched,
                            saving=1-elapsed("pair")/elapsed(best),
                            control_saving=1-elapsed("pair")/elapsed("stock1"),
                            needed=1-elapsed(best)/elapsed("stock1")))
    win = all(t["same"] and t["valid"] and t["saving"] > 0 for t in repeats)
    return dict(orders=repeats, win=win, practical=win and all(t["saving"] >= .05 for t in repeats),
                cheaper=all(t["matched"] and t["control_saving"] > 0 for t in repeats))


def process(studies, tok, reviews, *, local=False, repeat=None):
    studies = deepcopy(studies)
    if repeat is not None:
        if local or (repeat["host"]["size"], repeat["host"]["task"]) != ("14B","unique"):
            raise ValueError("unexpected replication")
        repeat = deepcopy(repeat)
        studies.append(repeat)
    cells, jobs, seen = set(), set(), set()
    for study in studies:
        h, rows = study["host"], study["rows"]
        size, task = h["size"], h["task"]
        if (task not in TASKS or ((size, task) in cells and study is not repeat) or h["model_sha256"] != MODELS_GGUF[size][-1]
                or h["arch"].lower() not in ("x86_64", "amd64") or not 1 <= h["threads"] <= 16
                or set(h["builds"]) != {"upstream", "metered"} or len(set(h["builds"].values())) != 2
                or not all(re.fullmatch("[0-9a-f]{64}", s) for s in h["builds"].values())):
            raise ValueError("unexpected model, build or duplicate group")
        if study is not repeat:
            cells.add((size, task))
        if not local:
            quota, period = h["cpu"]
            if (h.get("parity_bits") != [2,3,4,6]*2 or h["system"] != "Linux" or period <= 0 or quota != 4*period or h["threads"] != 4
                    or h["swap"] != 0 or h["memory"] != RAM[size] << 30 or not 0 < h["peak_bytes"] <= h["memory"]
                    or not h["processor"] or h["job"] in jobs or h["job"] <= 0 or h["run"] <= 0
                    or any(h[k] != value for k, value in h["builds"].items())):
                raise ValueError("unverified environment")
            jobs.add(h["job"])
        if [(r["repeat"], r["mode"]) for r in rows] != [(i, m) for i in range(2) for m in order(task, i)]:
            raise ValueError("incorrect order or missing row")
        for r in rows:
            check(r, tok, h, reviews)
            seen.add(r["digest"])
        study["result"] = compare(rows)
        study["transfer"] = replay(rows)
        if local and "file_cost" in h:
            study["deployment"] = charge_verification(study["transfer"], **h["file_cost"])
    if repeat:
        studies.pop()
        if any(s["host"]["run"] == repeat["host"]["run"] for s in studies):
            raise ValueError("repeat must be a separate run")
    if (not local and (cells != set(itertools.product(RAM, TASKS)) or seen != set(reviews))
            or local and len(studies) != 1):
        raise ValueError("incomplete experiment or review coverage")
    used = {d: reviews[d] for d in sorted(seen & reviews.keys())}
    if not all(type(r["pass"]) is bool and r["note"].strip() for r in used.values()):
        raise ValueError("invalid review")
    studies.sort(key=lambda s: (s["host"]["size"], list(TASKS).index(s["host"]["task"])))
    return dict(local=local, prompts=TASKS, reviews=used, draft_sha256=GGUF[1][-1], studies=studies, repeat=repeat)


def local_report(study, tok, path=None):
    reviews = json.loads((DOCS/"pair.json").read_text())["reviews"]
    data = process([study], tok, reviews, local=True)
    if path:
        with path.open("x", encoding="utf-8") as f:
            f.write(standalone(data, name="pair"))
    checked = data["studies"][0]
    return checked.get("deployment", checked["transfer"]["route"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenizer", type=Path, default=Path(".cache/qwen3/tokenizer.json"))
    p.add_argument("--verify-jobs", action="store_true", help="compare with public GitHub logs via gh")
    p.add_argument("--data", type=Path, default=DOCS/"pair.json")
    p.add_argument("--logs", type=Path, help="reconstruct from JOB.log files and reviews.json")
    p.add_argument("--run", type=int)
    p.add_argument("--repeat-run", type=int, help="optional 14B unique rerun in logs/repeat/")
    args = p.parse_args()
    verify(args.tokenizer, *MODELS["qwen3"].tokenizer)
    tok = Tokenizer.from_file(str(args.tokenizer))
    if args.logs:
        studies = [trial_log(f, args.run) for f in args.logs.glob("[0-9]*.log")]
        repeat = None
        if args.repeat_run:
            path, = (args.logs/"repeat").glob("[0-9]*.log")
            repeat = trial_log(path, args.repeat_run)
        data = process(studies, tok, json.loads((args.logs/"reviews.json").read_text()), repeat=repeat)
        args.data.write_text(json.dumps(data, separators=(",", ":"), allow_nan=False)+"\n")
    source = json.loads(args.data.read_text())
    data = process(source["studies"], tok, source["reviews"], repeat=source["repeat"])
    if source != data:
        raise ValueError("stale derived results")
    if args.verify_jobs:
        verify_jobs(data, tok)
    for s in data["studies"] + ([data["repeat"]] if data["repeat"] else []):
        print(s["host"]["size"], s["host"]["task"], json.dumps(s["result"]))


if __name__ == "__main__":
    main()
