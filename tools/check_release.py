"""Inspect the exact staged tree or an explicit Git revision before publishing."""

import argparse
import re
import subprocess
from pathlib import PurePosixPath

ROOT = {".github", "pagemoe", "docs", "tests", "research", "results", "tools", "integrations"}
TOP = {
    "README.md",
    "PROJECT_SCOPE.md",
    "CONTRIBUTING.md",
    ".gitignore",
    "LICENSE",
    "pyproject.toml",
    "MANIFEST.in",
    "setup.py",
    "SECURITY.md",
}
EXT = set("py md c h cpp rs mjs js cjs svg sh toml html yml css json wasm".split())
BLOCKED = {
    "private",
    "private-lab",
    "archive",
    "weights",
    "captures",
    "credentials",
    "datasets",
    "artifacts",
    "checkpoints",
    "logs",
    "secrets",
    "node_modules",
}
SECRET = re.compile(
    rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{32,}|github_pat_[A-Za-z0-9_]{40,}|sk-[A-Za-z0-9_-]{35,}|AKIA[A-Z0-9]{16}"
)
HOME = re.compile(rb"/(?:Users|home)/[^/\x00\s]{1,128}/|[A-Za-z]:\\Users\\", re.I)


def git(*args):
    return subprocess.check_output(["git", *args])


def validate(path, data, mode):
    p = PurePosixPath(path)
    if mode not in ("100644", "100755") or not path.isprintable():
        return "unsupported file or mode"
    if len(p.parts) == 1:
        if path not in TOP:
            return "unreviewed top-level file"
    else:
        if p.parts[0] not in ROOT or any(
            x.lower() in BLOCKED or x.lower().startswith(".env") for x in p.parts
        ):
            return "restricted path"
        if path not in ("docs/.nojekyll", "research/stripe-slabs.csv") and p.suffix[1:] not in EXT:
            return "unreviewed file type"
    if SECRET.search(data) or HOME.search(data):
        return "credential pattern or local home path"
    if data.startswith(b"version https://git-lfs.github.com/spec/"):
        return "large file pointer"
    if p.suffix == ".wasm":
        if p.parent != PurePosixPath("docs") or not data.startswith(b"\0asm\1\0\0\0"):
            return "unexpected binary"
    else:
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            return "invalid UTF-8"
        if b"\0" in data:
            return "binary data"


def check(ref):
    tree = git("rev-parse", "--verify", "--end-of-options", ref + "^{tree}").strip().decode()
    entries = git("ls-tree", "-rz", "-l", tree).split(b"\0")[:-1]
    failures = []
    with subprocess.Popen(
        ["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    ) as reader:
        for entry in entries:
            meta, name = entry.split(b"\t", 1)
            mode, kind, oid, size = meta.split()
            path = name.decode()
            if kind != b"blob" or int(size) > 4 * 1024**2:
                failures.append((path, "submodule or oversized file"))
                continue
            reader.stdin.write(oid + b"\n")
            reader.stdin.flush()
            if reader.stdout.readline().split() != [oid, kind, size]:
                raise ValueError("invalid object header")
            data = reader.stdout.read(int(size))
            if len(data) != int(size) or reader.stdout.read(1) != b"\n":
                raise ValueError("truncated Git object")
            reason = validate(path, data, mode.decode())
            if reason:
                failures.append((path, reason))
        reader.stdin.close()
    if reader.returncode:
        raise ValueError("Git read failed")
    if failures:
        raise SystemExit("\n".join(f"{path!r} rejected ({reason})" for path, reason in failures))
    print(f"Public tree checked ({len(entries)} files)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", help="commit or tree, defaults to staged content")
    args = parser.parse_args()
    check(args.ref or git("write-tree").decode().strip())
