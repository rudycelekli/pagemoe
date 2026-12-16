"""Bundle a trusted local PMV1 file with the offline reader and research results."""

import argparse
from base64 import b64encode
from gzip import compress
from hashlib import sha256
import json
from pathlib import Path
from pagemoe.votes import unpack

ROOT = Path(__file__).resolve().parents[1]


def page(bank):
    unpack(bank)

    def doc(name):
        return (ROOT / "docs" / name).read_text()

    study = "mac"
    for key in ["hosted", "mac"]:
        path = ROOT / "results" / f"votes-{key}.json"
        if sha256(bank).hexdigest() == json.loads(path.read_text())["digest"]:
            study = key
    html = doc("votes.html")
    mark = b64encode(doc("mark.svg").encode()).decode()
    html = html.replace('href="mark.svg"', 'href="data:,"').replace(
        'src="mark.svg"', f'src="data:image/svg+xml;base64,{mark}"'
    )
    html = html.replace(
        '<link rel="stylesheet" href="lab.css">', "<style>" + doc("lab.css") + "</style>"
    )
    for path in ("./", "votes.json", "online.html"):
        html = html.replace(f'href="{path}"', f'href="https://rudycelekli.github.io/pagemoe/{path}"')
    script = doc("votes.mjs").replace("export ", "") + "\n" + doc("votes-ui.mjs").split("\n", 1)[1]
    payload = b64encode(compress(bank, mtime=0)).decode()
    script = (
        f"window.inlineBank='{payload}';window.inlineStudy='{study}';window.inlineData="
        + doc("votes.json")
        + ";\n"
        + script
    )
    return html.replace(
        '<script type="module" src="votes-ui.mjs"></script>',
        '<script type="module">' + script + "</script>",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    with a.bank.open("rb") as f:
        html = page(f.read((1 << 20) + 1))
    with a.out.open("x") as f:
        f.write(html)
