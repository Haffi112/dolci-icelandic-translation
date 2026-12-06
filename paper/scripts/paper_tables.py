#!/usr/bin/env python3
"""Print the numbers the paper uses from paper/stats/ (made by paper_stats.py).

    python3 paper/scripts/paper_tables.py [STATS_DIR]     # default: paper/stats
"""
import csv, json, math, sys
from pathlib import Path

STATS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "stats"
BANK = ("bank", "bank+bracket")


def share(c, keys=BANK):
    n = sum(c.values())
    return sum(c.get(k, 0) for k in keys) / n if n else float("nan"), n


def main():
    r = json.loads((STATS / "paper_stats.json").read_text())
    doms = r["domains"]
    tot = {}
    for d in doms.values():
        for k, v in d.items():
            tot[k] = tot.get(k, 0) + v
    print("== main run, ok rows, by domain")
    print(f"{'domain':11}{'rows':>9}{'words(M)':>9}{'chars(M)':>9}{'turns':>6}{'prompt':>7}{'compl':>6}{'reas':>5}"
          f"{'found':>6}{'shown':>6}{'gl.ch':>6}{'%gloss':>7}{'gl/row':>7}{'%repair':>8}{'%multi':>7}")
    for name, d in list(doms.items()) + [("ALL", tot)]:
        n = d["rows"]
        print(f"{name:11}{n:>9,}{d['words']/1e6:>9.1f}{d['chars']/1e6:>9.1f}{d['turns']/n:>6.2f}"
              f"{d['prompt_tok']/n:>7.0f}{d['completion_tok']/n:>6.0f}{d['reasoning_tok']/n:>5.0f}"
              f"{d['n_found']/n:>6.1f}{d['n_shown']/n:>6.1f}{d['glossary_chars']/n:>6.0f}"
              f"{100*d['rows_with_gloss']/n:>7.1f}{d['glosses']/n:>7.2f}{100*d['repair_rows']/n:>8.2f}"
              f"{100*d['multi_call_rows']/n:>7.2f}")
    print(f"rows without any shown term: {tot['rows_no_terms']:,} ({100*tot['rows_no_terms']/tot['rows']:.2f}%)")
    print("turn hist", r["turn_hist"])
    print("chars hist", r["chars_hist"])
    print("shown hist", r["shown_hist"])
    print("gloss hist", r["gloss_hist"])
    print("top field", r["fields_top"])
    print("n fields", r["n_fields"])

    print("\n== stored outcomes, all ok main rows")
    for kind, c in r["outcome"].items():
        n = sum(c.values())
        print(kind, f"{n:,} terms", {k: f"{100*v/n:.1f}%" for k, v in sorted(c.items(), key=lambda x: -x[1])})
    print("specific by domain:")
    for dom, c in r["outcome_specific_by_domain"].items():
        s, n = share(c)
        print(f"  {dom:11}{n:>10,}  bank {100*s:.1f}%  english {100*c.get('english',0)/n:.2f}%  bracket "
              f"{100*(c.get('bracket',0)+c.get('bank+bracket',0))/n:.2f}%")

    P = r["pair"]
    print(f"\n== paired rows: {P['rows']:,}")
    for kind in ("specific", "general"):
        sm, nm = share(P["main"][kind])
        sp, npl = share(P["plain"][kind])
        print(f"{kind:9} terms {nm:,}: glossary {100*sm:.1f}%  plain {100*sp:.1f}%  diff {100*(sm-sp):.1f} pts")
        for arm in ("main", "plain"):
            c = P[arm][kind]; n = sum(c.values())
            print(f"   {arm:6}", {k: f"{100*v/n:.2f}%" for k, v in sorted(c.items(), key=lambda x: -x[1])})
    b = P["both_specific"]
    print("specific, joint:", b)
    n10, n01 = b.get("main=1 plain=0", 0), b.get("main=0 plain=1", 0)
    print(f"  discordant: glossary only {n10:,}, plain only {n01:,}; McNemar chi2 = {(n10-n01)**2/(n10+n01):.0f}")
    print("by domain (specific):")
    for dom, d in P["by_domain"].items():
        print(f"  {dom:11} rows {d['rows']:>6,} terms {d['spec_terms']:>8,}  glossary {100*d['spec_main_bank']/d['spec_terms']:.1f}%"
              f"  plain {100*d['spec_plain_bank']/d['spec_terms']:.1f}%  chars ratio {d['main_chars']/d['plain_chars']:.3f}"
              f"  brackets/row {d['main_glosses']/d['rows']:.2f} vs {d['plain_glosses']/d['rows']:.2f}")
    allr = sum(d["rows"] for d in P["by_domain"].values())
    mg = sum(d["main_glosses"] for d in P["by_domain"].values()); pg = sum(d["plain_glosses"] for d in P["by_domain"].values())
    mc = sum(d["main_chars"] for d in P["by_domain"].values()); pc = sum(d["plain_chars"] for d in P["by_domain"].values())
    print(f"  all: brackets/row {mg/allr:.3f} vs {pg/allr:.3f}; chars ratio {mc/pc:.4f}")

    print("\n== specific terms, largest gap (n >= 30)")
    rows = []
    with open(STATS / "per_term_specific.tsv", encoding="utf-8") as f:
        for t in csv.DictReader(f, delimiter="\t"):
            n, m, p = int(t["n"]), int(t["main_bank"]), int(t["plain_bank"])
            if n >= 30:
                rows.append((t["term"], n, m / n, p / n, t["main_used_top3"]))
    for t in sorted(rows, key=lambda x: -(x[2] - x[3]) * math.sqrt(x[1]))[:40]:
        print(f"  {t[0]:28}{t[1]:>6}  {100*t[2]:5.1f}%  {100*t[3]:5.1f}%  {t[4]}")
    print("\n== most frequent specific terms")
    for t in sorted(rows, key=lambda x: -x[1])[:25]:
        print(f"  {t[0]:28}{t[1]:>6}  {100*t[2]:5.1f}%  {100*t[3]:5.1f}%  {t[4]}")
    print("\n== specific terms the plain arm uses more (n >= 30)")
    for t in sorted(rows, key=lambda x: (x[2] - x[3]))[:12]:
        print(f"  {t[0]:28}{t[1]:>6}  {100*t[2]:5.1f}%  {100*t[3]:5.1f}%  {t[4]}")


if __name__ == "__main__":
    main()
