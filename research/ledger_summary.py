"""Descriptive statistics for a validated two-CPU matrix. Keep selected repeats separate."""
import ast
from statistics import median

from research.pair_report import counts


def function_tree(row):
    """Exploratory difference diagnosis. Ignore docstrings, comments and examples only."""
    if not row["quality"]["ok"] or "words" in row["quality"]:
        return None
    body = ast.parse(row["output"].strip().split("\n",1)[1][:-3]).body
    func, = [n for n in body if isinstance(n,ast.FunctionDef)]
    if not ast.get_docstring(func):
        return None
    func.body = func.body[1:]
    return ast.dump(func)


def contrast(groups, mode, baseline):
    """One pairing per order. The best wall control may vary across orders."""
    gains, request, same, matched, trees = [],[],0,0,[]
    for g in groups:
        for i,order in enumerate(g["results"][mode]["orders"]):
            by = {r["mode"]:r for r in g["rows"] if r["repeat"]==i}
            r = by[mode]
            b = by[order["best"] if baseline=="best" else baseline]
            gains.append(1-r["wall_ms"]/b["wall_ms"])
            request.append(1-r["total_ms"]/b["total_ms"])
            eq = r["ids"]==b["ids"] and r["stop"]==b["stop"]
            same += eq
            matched += eq and counts(r)==counts(b)
            if "words" not in r["quality"]:
                t = function_tree(r)
                trees.append(t is not None and t==function_tree(b))
    return dict(n=len(gains),wall_faster=sum(x>0 for x in gains),median_saving=median(gains),
                request_faster=sum(x>0 for x in request),median_request_saving=median(request),
                same_ids=same,matched_work=matched,code_orders=len(trees),same_function_tree=sum(trees))


def describe(groups):
    out = {}
    for mode in ("ledger","always","pair","censored","off"):
        results = [g["results"][mode] for g in groups]
        rows = [r for g in groups for r in g["rows"] if r["mode"]==mode]
        out[mode] = dict(strict=sum(r["win"] for r in results),practical=sum(r["practical"] for r in results),
                         feedback=sum(r["feedback"] for r in results),
                         medians={k:median(r[k] for r in rows) for k in
                                  ("first_visible_ms","wall_ms","decode_tps","p95_gap_ms")},
                         comparisons={b:contrast(groups,mode,b) for b in
                                      ("best","stock1","plain","off","pair","always","censored") if b!=mode})
    paths = [r["audit"] for g in groups for r in g["rows"] if r["mode"]=="ledger"]
    totals = {k:sum(a[k] for a in paths) for k in
              ("steps","offered","accepted","declined","virtual_hits","changed")}
    for k in ("offered_only","all_labels"):
        totals[k] = dict(width=sum(a[k][1]-a[k][0] for a in paths),
                         identified=sum(a[k][1]==a[k][0] for a in paths))
    totals["brier"] = [sum(a["steps"]*a["brier"][i] for a in paths)/totals["steps"] for i in (0,1)]
    totals.update({k:sum(g["consistency"][k] for g in groups)
                   for k in ("overlap","different_ids","different_hits")})
    out["diagnostics"] = totals
    checks = [g["arrival"]["always"] for g in groups]
    valid = [a for c in checks for a in c["orders"] if a is not None]
    out["arrival"] = dict(comparable=len(valid),sustained=sum(a["slack_ms"]>=0 for a in valid),
                          qualified_repeats=sum(c["repeated"] for c in checks),
                          minimum_slack_ms=min((a["slack_ms"] for a in valid),default=None))
    return out


def summary(data):
    studies = data["studies"]
    sizes = sorted({g["host"]["size"] for g in studies})
    result = {size:describe([g for g in studies if g["host"]["size"]==size]) for size in sizes}
    result["overall"] = describe(studies)
    if data.get("replica"):
        result["selected_repeat"] = describe([data["replica"]])
    return result
