"""Check the offline CI limits, then exercise the public benchmark command."""
import json
from pathlib import Path
import subprocess
import sys


def main():
    group = Path("/sys/fs/cgroup")
    cpu = (group/"cpu.max").read_text().split()
    memory = int((group/"memory.max").read_text())
    swap = int((group/"memory.swap.max").read_text())
    print("LIMITS", cpu, memory, swap, flush=True)
    if int(cpu[0]) != int(cpu[1]) or memory != 3*2**30 or swap:
        raise ValueError("unexpected container limits")
    path = Path("/tmp/records.jsonl")
    subprocess.run([sys.executable,"-m","research.replicate","/tmp/weights","backend",
                    "--task","train","--out",str(path)],check=True)
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if [r["type"] for r in records] != ["HOST"]+["REPLY"]*12+["RESULT"]:
        raise ValueError("incomplete replication")
    for record in records:
        print(record["type"],json.dumps(record["data"],separators=(",",":")))
    print("Cgroup memory peak",(group/"memory.peak").read_text())


if __name__=="__main__":
    main()
