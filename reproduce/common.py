"""Shared helpers for the reproduce/ scripts: where the data is, and how results are written.

Every script takes --data (default data/, where download.py puts the dataset) and --out
(default outputs/) and writes outputs/<group>.json, a flat {key: value} map. check.py compares
those files with reproduce/expected.json, which holds the values printed in the paper.
"""
import argparse, json, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def args(doc, **extra):
    ap = argparse.ArgumentParser(description=doc.strip().splitlines()[0])
    ap.add_argument("--data", type=Path, default=REPO / "data", help="the downloaded dataset (download.py)")
    ap.add_argument("--out", type=Path, default=REPO / "outputs")
    for name, kw in extra.items():
        ap.add_argument("--" + name.replace("_", "-"), **kw)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    return a


def num(x):
    """A number for the outputs: ints as they are, floats to 6 decimals. Rounding to the paper's
    digits is check.py's job, so that 0.475 is not printed as 0.47 here and 0.48 there."""
    return x if isinstance(x, int) else round(float(x), 6)


def need(path):
    if not Path(path).exists():
        sys.exit(f"missing {path}: run reproduce/download.py first (see README)")
    return Path(path)


def write(out_dir, group, values):
    path = Path(out_dir) / f"{group}.json"
    path.write_text(json.dumps(values, indent=1, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"{group}: {len(values)} numbers -> {path}")
    return path


def jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)
