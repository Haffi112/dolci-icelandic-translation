#!/usr/bin/env python3
"""Compare the reproduced numbers (outputs/*.json) with the paper's (reproduce/expected.json).

    python3 reproduce/check.py [--out outputs] [--all]

A number matches when it is within half a unit of the last printed digit (69.9 matches 69.86 and
69.94), or within an entry's own 'tol'. Prints the numbers that differ, a count per status and,
with --all, every row; writes the full table to outputs/check.md. Exit status 1 if any differs.

Statuses: ok; DIFFERS; not run (the script that makes it has not been run, e.g. the package step);
documented (the paper takes it from the run's logs or notes, not from a script; 'source' says where).
"""
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def parse(printed):
    """'1,235.8' -> (1235.8, 1); '-0.05' -> (-0.05, 2); '48' -> (48.0, 0)."""
    s = str(printed).replace(",", "").replace("−", "-").lstrip("+")
    d = len(s.split(".")[1]) if "." in s else 0
    return float(s), d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE.parent / "outputs")
    ap.add_argument("--all", action="store_true", help="print every row, not only the differences")
    a = ap.parse_args()
    exp = {k: v for k, v in json.loads((HERE / "expected.json").read_text(encoding="utf-8")).items() if not k.startswith("_")}
    got = {}
    for f in sorted(a.out.glob("*.json")):
        got.update(json.loads(f.read_text(encoding="utf-8")))

    rows, count = [], {}
    for key, e in exp.items():
        paper = e["paper"]
        if key.startswith("doc."):
            status, mine = "documented", ""
        elif key not in got:
            status, mine = "not run", ""
        elif isinstance(paper, bool) or (isinstance(paper, str) and len(paper) == 64 and "." not in paper):
            mine = got[key]
            status = "ok" if mine == paper else "DIFFERS"
        else:
            p, d = parse(paper)
            tol = e.get("tol", 0.5 * 10 ** -d + 1e-9)
            x = got[key]
            mine = f"{x:,.{d}f}" if isinstance(x, (int, float)) else str(x)
            status = "ok" if isinstance(x, (int, float)) and abs(x - p) <= tol else "DIFFERS"
        count[status] = count.get(status, 0) + 1
        rows.append((status, key, str(paper), str(mine), e["where"], e.get("note") or e.get("source", "")))

    lines = ["| status | key | paper | reproduced | where | note |", "|---|---|---|---|---|---|"]
    lines += [f"| {s} | `{k}` | {p} | {m} | {w} | {n} |" for s, k, p, m, w, n in rows]
    (a.out / "check.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    show = rows if a.all else [r for r in rows if r[0] == "DIFFERS"]
    w = max([len(r[1]) for r in show] + [3])
    for s, k, p, m, where, note in show:
        print(f"{s:10} {k:{w}}  paper {p:>14}  reproduced {m:>14}  ({where}){'  ' + note if note else ''}")
    if got.get("terms.parts", 128) < 128:
        print(f"note: paper_stats ran on {got['terms.parts']} of 128 parts (smoke test); the terms and size numbers will differ")
    print("; ".join(f"{k} {v}" for k, v in sorted(count.items())), f"(full table: {a.out / 'check.md'})")
    sys.exit(1 if count.get("DIFFERS") else 0)


if __name__ == "__main__":
    main()
