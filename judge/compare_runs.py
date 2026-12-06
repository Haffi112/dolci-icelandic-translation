#!/usr/bin/env python3
"""Paired comparison of two judge settings on the same items (e.g. Opus blind, prompt j1, against
Opus with the term list, prompt j2). Only items that both settings judged in both orders count.

    python3 judge/compare_runs.py judge/runs/pilot_j1/results.jsonl:opus-low \
        judge/runs/pilot_j2/results.jsonl:opus-low-j2 > judge/runs/pilot_j2/compare_j1_j2.md
"""
import json, random, re, sys
from collections import Counter, defaultdict


def load(spec):
    path, _, judge = spec.rpartition(":")
    by = defaultdict(dict)
    for line in open(path):
        r = json.loads(line)
        if r["judge"] == judge and r["status"] == "ok":
            by[r["item"]][r["order"]] = r
    return judge, {i: od for i, od in by.items() if "xy" in od and "yx" in od}


def arm(r, key="overall"):
    v = r["verdict"][key]
    return r["a_arm"] if v == "A" else r["b_arm"] if v == "B" else "tie"


def score(od, key="overall"):
    first = od["xy"]["a_arm"]
    sc = lambda a: 0.5 if a == "tie" else 1.0 if a == first else 0.0  # noqa: E731
    return (sc(arm(od["xy"], key)) + sc(arm(od["yx"], key))) / 2


def major(od, which):
    """Share of the two calls that flag a major error in the item's first (which=0) or second arm."""
    name = od["xy"]["a_arm"] if which == 0 else od["xy"]["b_arm"]
    n = 0
    for r in od.values():
        v = r["verdict"]
        n += (v["errors_a"] if r["a_arm"] == name else v["errors_b"]) == "major"
    return n / 2


def boot(xs, n=4000, seed=1):
    rng = random.Random(seed)
    ms = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def res(s):
    return "first" if s > 0.5 else "second" if s < 0.5 else "tie"


def main():
    (j1, A), (j2, B) = load(sys.argv[1]), load(sys.argv[2])
    out = [f"# Paired comparison: `{j1}` against `{j2}`\n"]
    for kind, first in (("real", "glossary"), ("null", "plain (final)")):
        items = sorted(i for i in A if i in B and i.startswith(kind + ":"))
        if not items:
            continue
        out.append(f"## {kind} items (n = {len(items)}; score for the {first} arm, 0.5 = no preference)\n")
        out.append(f"| measure | {j1} | {j2} | difference ({j2} minus {j1}) [95% CI, paired bootstrap] |")
        out.append("|---|---|---|---|")
        for label, f in (("overall score", lambda od: score(od)), ("terminology score", lambda od: score(od, "terminology")),
                         (f"major errors, {first}", lambda od: major(od, 0)), ("major errors, other arm", lambda od: major(od, 1))):
            a = [f(A[i]) for i in items]
            b = [f(B[i]) for i in items]
            d = [y - x for x, y in zip(a, b)]
            lo, hi = boot(d)
            alo, ahi = boot(a)
            blo, bhi = boot(b)
            out.append(f"| {label} | {sum(a) / len(a):.3f} [{alo:.3f}, {ahi:.3f}] | {sum(b) / len(b):.3f} [{blo:.3f}, {bhi:.3f}] | "
                       f"{sum(d) / len(d):+.3f} [{lo:+.3f}, {hi:+.3f}] |")
        ct = Counter((res(score(A[i])), res(score(B[i]))) for i in items)
        out.append(f"\nPer-item outcome, rows {j1}, columns {j2} (first = {first} arm wins):\n")
        out.append("| | first | tie | second |")
        out.append("|---|---|---|---|")
        for r_ in ("first", "tie", "second"):
            out.append(f"| {r_} | " + " | ".join(str(ct[(r_, c)]) for c in ("first", "tie", "second")) + " |")
        cons = [arm(od["xy"]) == arm(od["yx"]) for od in (B[i] for i in items)]
        cons1 = [arm(od["xy"]) == arm(od["yx"]) for od in (A[i] for i in items)]
        out.append(f"\nSame verdict in both orders: {j1} {sum(cons1) / len(cons1):.0%}, {j2} {sum(cons) / len(cons):.0%}.\n")
        if kind == "real":
            doms = sorted({A[i]["xy"]["domain"] for i in items})
            out.append(f"By domain (overall score): \n\n| domain | n | {j1} | {j2} |\n|---|---|---|---|")
            for d_ in doms:
                its = [i for i in items if A[i]["xy"]["domain"] == d_]
                out.append(f"| {d_} | {len(its)} | {sum(score(A[i]) for i in its) / len(its):.2f} | "
                           f"{sum(score(B[i]) for i in its) / len(its):.2f} |")
            T = re.compile(r"\bílag|\bfrálag|staðalílag", re.I)
            for j, R in ((j1, A), (j2, B)):
                c = Counter(arm(r) for i in items for r in R[i].values() if T.search(r["verdict"]["reason"]))
                out.append(f"\n{j}: calls whose reason names ílag/frálag, by the arm favoured: {dict(c)}")
            out.append("")
    print("\n".join(out))


if __name__ == "__main__":
    main()
