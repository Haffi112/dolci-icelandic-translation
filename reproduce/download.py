#!/usr/bin/env python3
"""Download the analysis package from Hugging Face into data/.

The package was withdrawn in December 2026 because it holds term-bank entries that are not ours to
redistribute, so this fails without access to it (see README.md).

    python3 reproduce/download.py                      # the small files (about 110 MB)
    python3 reproduce/download.py --with-package       # also both arms in full (auto/ and plain/, about 6.4 GB)
    python3 reproduce/download.py --package-parts 2    # a smoke test: auto/ parts 0 and 1 and all of plain/ (about 270 MB)

Small files: stats.json, SHA256SUMS, checks/, logs/, docs/, inputs/, paper_stats/, judge/, pilot/.
The package: auto/part-*.jsonl.gz (the main run, 128 parts) and plain/part-*.jsonl.gz (the plain arm,
20 parts), not the superseded/ folders.

--revision pins a tag or commit of the dataset.
"""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "hafsteinn/dolci-instruct-is-muse"
SMALL = ["stats.json", "SHA256SUMS", "README.md", "checks/**", "logs/**", "docs/**",
         "inputs/**", "paper_stats/**", "judge/**", "pilot/**"]
PLAIN = ["plain/part-*.jsonl.gz"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    ap.add_argument("--with-package", action="store_true", help="also auto/ and plain/ in full (about 6.4 GB)")
    ap.add_argument("--package-parts", type=int, default=0, help="also the first N parts of auto/ and all of plain/")
    ap.add_argument("--revision", default=None, help="a tag or commit of the dataset repo")
    a = ap.parse_args()
    patterns = list(SMALL)
    if a.with_package:
        patterns += ["auto/part-*.jsonl.gz"] + PLAIN
    elif a.package_parts:
        patterns += [f"auto/part-{i:04d}.jsonl.gz" for i in range(a.package_parts)] + PLAIN
    path = snapshot_download(REPO, repo_type="dataset", revision=a.revision, local_dir=a.out,
                             allow_patterns=patterns)
    print(f"downloaded to {path}")


if __name__ == "__main__":
    main()
