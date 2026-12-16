import json
from pathlib import Path
import unittest

from research.compact_report import report, validate, faster


class CompactReportTest(unittest.TestCase):
    def test_dashboard(self):
        studies = report()
        self.assertEqual(json.dumps(studies, indent=2, allow_nan=False)+"\n",
                         Path("docs/compact.json").read_text())
        for name, study in studies.items():
            self.assertEqual(study["total"]["n"], 24 if name.endswith("routed") else 32)
        self.assertEqual(studies["depth"]["total"]["wins"], 11)
        self.assertEqual(studies["routed"]["sensitivity"]["n"], 23)
        self.assertEqual(studies["depth"]["sensitivity"]["n"], 30)

    def test_map(self):
        chart = json.loads(Path("docs/compact-map.json").read_text())
        study = json.loads(Path("results/compact-routed.json").read_text())
        row = next(r for r in study["rows"] if r["expert"] == 40)
        self.assertEqual(chart["source"], row["hash"])
        self.assertEqual(len(chart["map"]), 128)
        self.assertTrue(all(0 <= v < 2**32 for v in chart["map"]))
        self.assertEqual(sum(bin(v).count("1") for v in chart["map"]),
                         4096-row["build"]["compact"]["removed"])

    def test_gate(self):
        controls = {k: {"ratio": 1.1} for k in ["raw", "rawLate", "compact"]}
        self.assertTrue(faster(controls))
        for key in controls:
            self.assertFalse(faster({**controls, key: {"ratio": 1}}))

    def test_corruption(self):
        for change in (
                lambda rows: rows.pop(),
                lambda rows: rows.append(rows[0]),
                lambda rows: rows[0]["build"]["paired"].update(bytes=1),
                lambda rows: rows[0]["trials"][0].update(nmse=1e-5),
                lambda rows: rows[0]["trials"][0]["result"]["paired"]["ms"].pop(),
                lambda rows: rows[0]["trials"][0]["result"]["raw"]["ms"].__setitem__(0, float("nan")),
                lambda rows: rows[0]["trials"][0]["result"].pop("rawLate")):
            data = json.loads(Path("results/paired-fresh.json").read_text())
            change(data["rows"])
            with self.assertRaises(ValueError):
                validate(data, "paired-fresh")

    def test_prefix_replay(self):
        replay = json.loads(Path("results/compact-replay.json").read_text())
        self.assertEqual(set(replay), {"native", "Haswell", "SkylakeX"})
        self.assertEqual(len({v["ranges"] for v in replay.values()}), 1)
        for core, run in replay.items():
            self.assertEqual(set(run["inputs"]), {"queue", "sky", "violin"})
            self.assertEqual(run["downloaded"] > 0, core == "native")
            for key in ("compact", "paired"):
                trial = json.loads(Path(f"results/{key}-routed.json").read_bytes())
                refs = {f"{row['expert']}/{p['scenario']}": p["output"]
                        for row in trial["rows"] for p in row["trials"]}
                self.assertEqual(set(run["outputs"]), set(refs))
                self.assertEqual(sum(run["outputs"][k] == refs[k] for k in refs), run["matches"][key])
        self.assertEqual(replay["native"]["inputs"], replay["SkylakeX"]["inputs"])
        self.assertEqual(replay["native"]["outputs"], replay["SkylakeX"]["outputs"])
        self.assertTrue(all(replay["native"]["inputs"][k] != v for k, v in replay["Haswell"]["inputs"].items()))
