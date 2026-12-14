"""Check literal moving_average doctests by arithmetic. Never execute model code."""
import ast
import doctest
import math
import re


def scalar(node):
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        sign, node = -1, node.operand
    if not isinstance(node, ast.Constant) or type(node.value) not in (int, float):
        raise ValueError("expected a numeric literal")
    if not abs(node.value) < 1e12:
        raise ValueError("numeric literal outside review range")
    return sign*node.value


def numbers(node):
    if not isinstance(node, ast.List) or len(node.elts)>100:
        raise ValueError("expected a short list")
    return [scalar(x) for x in node.elts]


def check_example(example):
    call = ast.parse(example.source, mode="eval").body
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
            and call.func.id=="moving_average" and len(call.args)==2 and not call.keywords):
        raise ValueError("unsupported example")
    values = numbers(call.args[0])
    width = scalar(call.args[1])
    if type(width) is not int or width < 1:
        raise ValueError("expected a positive integer")
    claimed = numbers(ast.parse(example.want, mode="eval").body)
    expected = [math.fsum(values[i:i+width])/width for i in range(len(values)-width+1)]
    return len(claimed)==len(expected) and all(
        math.isclose(x,y,rel_tol=1e-9,abs_tol=1e-12) for x,y in zip(claimed,expected))


def check_text(text):
    """Only screen the arithmetic of examples, never infer function correctness."""
    result = dict(total=0, verified=0, incorrect=0, unsupported=0)
    match = re.fullmatch(r"```python\s*\n(.+?)\n```", text.strip(), re.S)
    if not match or len(text)>12000:
        return result
    errors = (SyntaxError, ValueError, RecursionError, TypeError, OverflowError)
    try:
        body = ast.parse(match[1]).body
        if len(body)!=1 or not isinstance(body[0],ast.FunctionDef) or body[0].name!="moving_average":
            return result
        examples = doctest.DocTestParser().get_examples(ast.get_docstring(body[0]) or "")
    except errors:
        return result
    for example in examples:
        result["total"] += 1
        try:
            result["verified" if check_example(example) else "incorrect"] += 1
        except errors:
            result["unsupported"] += 1
    return result
