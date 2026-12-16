"""Hash only the public ranges used by the opt-in browser demo."""
import json
from hashlib import sha256
from pathlib import Path

from pagemoe.storage import amazon
from research.expert_trial import KEY, PARTS

if __name__ == "__main__":
    s = amazon(3)
    source = json.loads(Path("results/window-routed.json").read_text())
    ids = source["routes"][1]
    assert set(ids) == {51, 148, 40, 239, 15, 205, 142, 233}
    result = {}
    for expert in (40, 51, 148, 15, 239, 205, 142, 233):
        parts = []
        for part in (*PARTS, "expert_output_norm.scale"):
            info = s.info[KEY+part]
            start, end = info["data_offsets"]
            size = (end-start)//256
            pos = s.base+start+size*expert
            parts.append([pos, size, sha256(s.read(pos, size)).hexdigest()])
        record = next(row for row in source["rows"] if row["expert"] == expert)
        result[expert] = dict(parts=parts, raw=record["build"]["raw"]["hash"],
                              compact=record["build"]["compact"]["hash"])
        print(expert, flush=True)
    Path("docs/fleet-ranges.json").write_text(json.dumps(result, indent=2)+"\n")
