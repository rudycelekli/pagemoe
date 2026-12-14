"""Separate native comparison on the existing 4B local weights."""
import argparse
import json
from pathlib import Path
import platform
import time

import psutil

from pagemoe.adapters import MODELS
from pagemoe.bench import trial
from pagemoe.horizon import native_prices
from pagemoe.qwen import Decoder
from research.device_trial import TASKS


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    args=p.parse_args()
    def create(mode):
        return Decoder(args.root,MODELS["qwen3-4b"],tile=32,window_mib=8,adaptive=True,
                       lookup=False if mode=="plain" else mode)
    def record(tag,data):
        print(tag,json.dumps(data,separators=(",",":"),allow_nan=False),flush=True)
    record("HOST",dict(system=platform.system(),arch=platform.machine(),ram=psutil.virtual_memory().total,
                       cpus=psutil.cpu_count(),size="4B",tile=32,window_mib=8))
    model=create("plain")
    try:
        begin=time.perf_counter()
        prices,samples=native_prices(model)
        record("CALIBRATION",dict(prices_us=prices,samples=samples,total_s=time.perf_counter()-begin))
    finally:
        model.close()
    for task in ("revision","code","refactor","writing"):
        for i in (0,1):
            modes=("plain","device","paced")
            for mode in modes if i==0 else modes[::-1]:
                print("Starting",task,i,mode,flush=True)
                begin=time.perf_counter()
                model=create(mode)
                load=time.perf_counter()-begin
                try:
                    model.device_prices,model.device_tile=prices,32
                    prompt=TASKS[task]
                    row=trial(model,prompt,512)
                    record("REPLY",dict(row,mode=mode,repeat=i,task=task,size="4B",load_s=load,
                        input_ids=model.ids(prompt),output=model.tokenizer.decode(row["ids"]),
                        stop="eos" if len(row["ids"])<512 else "limit",lookup=model.lookup_stats))
                finally:
                    model.close()


if __name__=="__main__":
    main()
