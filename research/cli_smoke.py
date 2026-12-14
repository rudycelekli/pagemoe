"""Smoke-test the installed wheel outside the source tree on a read-only cache."""
import json
from pathlib import Path
import subprocess


def main():
    limit = int(Path("/sys/fs/cgroup/memory.max").read_text())
    expected = {3840<<20:"plain",6<<30:"pulse"}[limit]
    common = ["--directory","/lab/models"]
    def run(*args, prompt=None):
        result = subprocess.run(["/lab/venv/bin/pagemoe",*args],input=prompt,capture_output=True,
                              text=True,cwd="/tmp",timeout=600)
        if result.returncode:
            print(result.stderr[-1200:],flush=True)
            result.check_returncode()
        return result
    plan = json.loads(run("gguf-fit","--json",*common).stdout)
    if plan["threads"]!=2 or plan["forecasts"][0]["mode"]!=expected:
        raise ValueError("incorrect admission")
    result = run("gguf",*common,"--mode","auto","--tokens","128","--binary","/lab/backend/metered",
                 prompt="In one paragraph, describe how trees change through the four seasons.")
    stats = json.loads(result.stderr.splitlines()[-1])
    print("CLIENT",limit,json.dumps(stats))
    if limit==3840<<20:
        controls = [*common,"--tokens","96","--binary","/lab/backend/metered","--profile-dir","/tmp/prices"]
        source="The tea shop serves black tea, green tea, fruit tea and herbal tea on the patio. "
        prompt="Repeat the following paragraph exactly. Return only the paragraph.\n\n"+source*7
        for mode in ("device","auto"):
            trial = run("gguf",*controls,"--mode",mode,prompt=prompt)
            s = json.loads(trial.stderr.splitlines()[-1])
            print("DEVICE",json.dumps(s),flush=True)
            if (s["mode"]!="device" or s["profile_reused"]!=(mode=="auto")
                    or (s["calibration_s"]>0)!=(mode=="device") or not trial.stdout.strip()
                    or s["controller_rounds"]<1 or s["tokens"]<16):
                raise ValueError("profile was not measured and reused")
        path,=Path("/tmp/prices").glob(".pagemoe-*.json")
        if set(json.loads(path.read_text()))!={"version","device","created","prices_us"}:
            raise ValueError("unexpected profile fields")
    if (stats["mode"]!=expected or stats["tokens"]<16 or not result.stdout.strip()
            or (expected=="pulse" and not stats["draft_widths"].get("2"))):
        raise ValueError("auto did not execute the expected path")


if __name__=="__main__":
    main()
