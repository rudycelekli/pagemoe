"""Lossless restoration test for sampled Amazon Ergo BF16 tiles."""
import argparse
from hashlib import sha256
import json
import platform
from statistics import median
import time

import numpy as np

from pagemoe.storage import REV, Shard

LAYERS = (1,16,32,48,63)
BLOCK = 2**21
MODES = ("raw", "expand", "zstd", "shuffle", "packed")


def test_tile(tile):
    import zstandard as z
    from pagemoe import _cpu

    target = (np.frombuffer(tile,"<u2").astype("=u4")<<16).tobytes()
    compressor = z.ZstdCompressor(level=1)
    decoder = z.ZstdDecompressor()
    raw = [tile[i:i+BLOCK] for i in range(0,len(tile),BLOCK)]

    def compress(src, mode):
        if mode=="packed":
            return _cpu.pack_bf16(src)
        if mode=="shuffle":
            src = np.frombuffer(src,"u1").reshape(-1,2).T.tobytes()
        return compressor.compress(src)

    def restore(src, mode):
        if mode=="raw":
            return (np.frombuffer(src,"<u2").astype("=u4")<<16).tobytes()
        if mode in ("shuffle","zstd"):
            src = decoder.decompress(src, max_output_size=BLOCK)
            if mode=="shuffle":
                src = np.frombuffer(src,"u1").reshape(2,-1).T.tobytes()
        return _cpu.expand_bf16(src,BLOCK//2)

    output, cache = {}, {}
    for mode in MODES:
        if mode in ("raw","expand"):
            blocks, elapsed = raw, 0
        else:
            start = time.perf_counter_ns()
            blocks = [compress(src,mode) for src in raw]
            elapsed = time.perf_counter_ns()-start
        cache[mode] = blocks
        output[mode] = dict(encode_ns=elapsed, bytes=sum(map(len,blocks))+
                            (0 if blocks is raw else 8*len(blocks)), restore_ns=[])
    for lap in range(5):
        for mode in MODES[lap:]+MODES[:lap]:
            start = time.perf_counter_ns()
            pieces = [restore(b,mode) for b in cache[mode]]
            elapsed = time.perf_counter_ns()-start
            if b"".join(pieces)!=target:
                raise ValueError("bit mismatch")
            del pieces
            if lap:
                output[mode]["restore_ns"].append(elapsed)
    return output


def source():
    for layer in (*LAYERS,None):
        index = layer+2 if layer is not None else 1
        src = Shard(f"https://huggingface.co/Amazon-FMR/Ergo/resolve/{REV}/model-{index:05}-of-00065.safetensors",
                    remote=True)
        names = ["output.weight"] if layer is None else [
            f"layers.{layer}.attention.{proj}.weight" for proj in ("wqkv","wo")]
        for name in names:
            t = src.info[name]
            if t["dtype"]!="BF16" or t["shape"][1:]!=[8192] or t["shape"][0]<2048:
                raise ValueError("layout mismatch")
            yield name,src.read(src.base+t["data_offsets"][0],16*BLOCK)


def evaluate():
    import zstandard
    results={}
    for name, tile in source():
        result=test_tile(tile)
        results[name]=dict(sha256=sha256(tile).hexdigest(),methods=result)
        print(name,result["packed"]["bytes"],flush=True)
    return dict(revision=REV,numpy=np.__version__,zstd=zstandard.__version__,
                arch=platform.machine(),results=results)


def summarize(data):
    names = [f"layers.{i}.attention.{p}.weight" for i in LAYERS for p in ("wqkv","wo")]
    rows=data["results"]
    if data["revision"]!=REV or set(rows)!=set(names+["output.weight"]):
        raise ValueError("missing or wrong tensors")
    result={}
    for group, keys in (("attention",names),("head",["output.weight"])):
        result[group]={}
        for mode in MODES:
            entries=[rows[k]["methods"][mode] for k in keys]
            if any(len(x["restore_ns"])!=4 or min(x["restore_ns"])<=0 or x["bytes"]<=0
                   or x["encode_ns"]<0 for x in entries):
                raise ValueError("invalid sample")
            result[group][mode]=dict(
                stored_bytes=sum(x["bytes"] for x in entries),
                savings=1-sum(x["bytes"] for x in entries)/(len(keys)*16*BLOCK),
                median_restore_ms=median(median(x["restore_ns"]) for x in entries)/1e6,
                median_encode_ms=median(x["encode_ns"] for x in entries)/1e6)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record",default="results/ergo-attention.json")
    p.add_argument("--fetch",action="store_true")
    args=p.parse_args()
    if args.fetch:
        data=evaluate()
        summarize(data)
        with open(args.record,"x") as f:
            json.dump(data,f,indent=2)
            f.write("\n")
    with open(args.record) as f:
        print(json.dumps(summarize(json.load(f)),indent=2))
