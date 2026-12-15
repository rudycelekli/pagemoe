"""Static inspection of public task examples. Never execute generated source."""
import ast
import collections
import io
import re
import tokenize

CASES = {"batches":{"empty","exact","short"}, "balances":{"empty","cancel","negative"}}


def example(task, args):
    items = args[0]
    if not isinstance(items,list):
        raise ValueError("expected a list")
    if task=="batches":
        if len(args)!=2 or type(args[1]) is not int or args[1]<=0:
            raise ValueError("expected a positive batch size")
        size = args[1]
        groups = []
        for i,x in enumerate(items):
            if not i%size:
                groups.append([])
            groups[-1].append(x)
        return groups, {"empty" if not items else "short" if len(items)%size else "exact"}
    if task!="balances" or len(args)!=1:
        raise ValueError("unexpected example")
    sums = collections.defaultdict(list)
    for name,amount in items:
        if not isinstance(name,str) or type(amount) is not int:
            raise ValueError("invalid entry")
        sums[name].append(amount)
    cases = set() if items else {"empty"}
    expected = {k:sum(v) for k,v in sums.items()}
    if any(not expected[k] and any(v) for k,v in sums.items()):
        cases.add("cancel")
    if any(v<0 for v in expected.values()):
        cases.add("negative")
    return expected, cases


def inspect_code(task, text):
    failed = dict(ok=False, assertions=[], missing=sorted(CASES[task]))
    block = re.fullmatch(r"```python[ \t]*\n(.+?)\n```",text.strip(),re.S)
    if not block:
        return failed
    try:
        tree = ast.parse(block[1])
        func, = [n for n in tree.body if isinstance(n,ast.FunctionDef)]
        comments = [t for t in tokenize.generate_tokens(io.StringIO(block[1]).readline)
                    if t.type==tokenize.COMMENT]
        if (func.name!=task or not ast.get_docstring(func) or not comments
                or any(isinstance(n,(ast.Import,ast.ImportFrom)) for n in ast.walk(tree))):
            return failed
        checks, found = [],set()
        for n in tree.body:
            if not isinstance(n,ast.Assert):
                continue
            expr = n.test
            if not (isinstance(expr,ast.Compare) and len(expr.ops)==1 and isinstance(expr.ops[0],ast.Eq)):
                return failed
            call = expr.left
            if not (isinstance(call,ast.Call) and isinstance(call.func,ast.Name)
                    and call.func.id==task and not call.keywords):
                return failed
            expected, cases = example(task,[ast.literal_eval(x) for x in call.args])
            actual = ast.literal_eval(expr.comparators[0])
            check = type(actual)==type(expected) and actual==expected
            checks.append(check)
            if check:
                found.update(cases)
        missing = sorted(CASES[task]-found)
        return dict(ok=len(checks)>=3 and all(checks) and not missing, assertions=checks, missing=missing)
    except (ValueError,TypeError,IndexError,RecursionError,OverflowError,SyntaxError,tokenize.TokenError):
        return failed


def inspect(task,text):
    if task in CASES:
        return inspect_code(task,text)
    words = len(text.split())
    contact = "clay@example.org" if task=="move" else "notes@example.org"
    return dict(ok=130<=words<=160 and contact in text, words=words)
