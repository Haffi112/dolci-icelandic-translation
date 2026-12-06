#!/usr/bin/env python3
"""Check the downloaded package files (auto/ and plain/ parts) against the dataset's SHA256SUMS.

    python3 reproduce/verify_package.py [DATA] [--parts N]     # N: only auto parts 0..N-1 (plain: all)
"""
import argparse, hashlib, re, sys
from pathlib import Path

PART = re.compile(r"^(?:\./)?(auto|plain)/part-(\d{4})\.jsonl\.gz$")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data", nargs="?", type=Path, default=Path("data"))
    ap.add_argument("--parts", type=int, default=128)
    a = ap.parse_args()
    bad = n = 0
    for line in (a.data / "SHA256SUMS").read_text().splitlines():
        digest, _, name = line.partition("  ")
        m = PART.match(name)
        if not m or (m[1] == "auto" and int(m[2]) >= a.parts):
            continue
        n += 1
        path = a.data / m[1] / f"part-{m[2]}.jsonl.gz"
        if not path.exists() or sha256(path) != digest:
            bad += 1
            print(f"MISMATCH or missing: {path}", file=sys.stderr)
    print(f"{n - bad} of {n} package files match SHA256SUMS")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
