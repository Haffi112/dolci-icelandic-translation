#!/usr/bin/env python3
"""The dataset's size (Section 6) and term use (Section 7.1, Table 4, Discussion) from the output of
paper/scripts/paper_stats.py.

    python3 reproduce/terms_numbers.py                               # the published paper_stats/ (data/paper_stats)
    python3 reproduce/terms_numbers.py --stats outputs/paper_stats   # after reproduce/package.sh recomputed them

paper_stats.py reads the full package (auto/ and plain/, 6.4 GB) and takes about an hour on two
cores; reproduce/package.sh runs it. This script only reads its outputs (seconds), so it also checks
the published ones against the paper without the package.
"""
import csv, json
from pathlib import Path

from common import args, need, num, write

BANK = ("bank", "bank+bracket")
TABLE4 = ["standard input", "standard output", "integrating factor", "scalability", "time complexity",
          "binary search", "linked list", "floating point number", "decimal places", "machine learning",
          "binary tree", "step by step", "standard deviation"]


def share(c, keys=BANK):
    n = sum(c.values())
    return sum(c.get(k, 0) for k in keys) / n, n


def main():
    a = args(__doc__, stats=dict(type=Path, default=None, help="paper_stats.py output folder (default: DATA/paper_stats)"))
    st = need(a.stats or a.data / "paper_stats")
    r = json.loads(need(st / "paper_stats.json").read_text())
    v = {}

    # Section 6, size: every ok row of the main run, by domain
    doms = r["domains"]
    tot = {k: sum(d[k] for d in doms.values()) for k in doms["Chat"]}
    n = tot["rows"]
    v["size.ok_rows"] = n
    rest = {k: tot[k] - doms["Tool Use"][k] for k in tot}
    v["size.no_tooluse.rows"] = rest["rows"]
    v["size.no_tooluse.chars_billion"] = num(rest["chars"] / 1e9)
    v["size.no_tooluse.words_million"] = num(rest["words"] / 1e6)
    v["size.one_prompt_one_answer"] = r["turn_hist"]["2"]
    v["size.one_prompt_one_answer_pct"] = num(100 * r["turn_hist"]["2"] / n)
    v["size.tooluse.rows"] = doms["Tool Use"]["rows"]
    v["size.tooluse.turns_per_row"] = num(doms["Tool Use"]["turns"] / doms["Tool Use"]["rows"])
    v["size.glossary_terms_per_row"] = num(tot["n_shown"] / n)
    v["size.glossary_chars_per_row"] = num(tot["glossary_chars"] / n)
    v["size.rows_without_glossary_pct"] = num(100 * tot["rows_no_terms"] / n)
    for f in ("computing", "mathematics", "engineering", "economics"):
        v[f"size.top_field.{f}_pct"] = num(100 * r["fields_top"][f] / n)
    v["size.rows_with_bracket_pct"] = num(100 * tot["rows_with_gloss"] / n)
    v["size.brackets_per_row"] = num(tot["glosses"] / n)
    v["size.repair_rows_pct"] = num(100 * tot["repair_rows"] / n)

    # Section 7.1: the paired rows
    P = r["pair"]
    v["pair.rows"] = P["rows"]
    for kind in ("specific", "general"):
        sm, nm = share(P["main"][kind])
        sp, _ = share(P["plain"][kind])
        v[f"pair.{kind}.terms"] = nm
        v[f"pair.{kind}.glossary_pct"] = num(100 * sm)
        v[f"pair.{kind}.plain_pct"] = num(100 * sp)
    b = P["both_specific"]
    v["pair.specific.glossary_only"] = b["main=1 plain=0"]
    v["pair.specific.plain_only"] = b["main=0 plain=1"]
    for dom, d in P["by_domain"].items():
        g, p = 100 * d["spec_main_bank"] / d["spec_terms"], 100 * d["spec_plain_bank"] / d["spec_terms"]
        v[f"pair.by_domain.{dom}.glossary_pct"] = num(g)
        v[f"pair.by_domain.{dom}.plain_pct"] = num(p)
        v[f"pair.by_domain.{dom}.gap_points"] = num(g - p)
    bd = P["by_domain"].values()
    rows = sum(d["rows"] for d in bd)
    v["pair.chars_more_pct"] = num(100 * (sum(d["main_chars"] for d in bd) / sum(d["plain_chars"] for d in bd) - 1))
    v["pair.brackets_per_row.glossary"] = num(sum(d["main_glosses"] for d in bd) / rows)
    v["pair.brackets_per_row.plain"] = num(sum(d["plain_glosses"] for d in bd) / rows)

    # Section 7.1: stored outcome of every specific term in the main run
    c = r["outcome"]["specific"]
    ns = sum(c.values())
    v["stored.specific.terms_million"] = num(ns / 1e6)
    v["stored.specific.bank_pct"] = num(100 * (c["bank"] + c["bank+bracket"]) / ns)
    v["stored.specific.own_pct"] = num(100 * c["own"] / ns)
    v["stored.specific.english_pct"] = num(100 * c["english"] / ns)
    v["stored.specific.bracket_pct"] = num(100 * c["bracket"] / ns)

    # Table 4, the per-term examples, and the Discussion's counts (per_term_specific.tsv)
    terms = {}
    with open(need(st / "per_term_specific.tsv"), encoding="utf-8") as f:
        for t in csv.DictReader(f, delimiter="\t"):
            terms[t["term"]] = (int(t["n"]), int(t["main_bank"]), int(t["plain_bank"]))
    for t in TABLE4 + ["quadratic equation", "social media"]:
        nn, m, p = terms[t]
        v[f"term.{t}.glossary_pct"] = num(100 * m / nn)
        v[f"term.{t}.plain_pct"] = num(100 * p / nn)
    v["term.table4.n_min"] = min(terms[t][0] for t in TABLE4)
    v["term.table4.n_max"] = max(terms[t][0] for t in TABLE4)
    freq = {t: x for t, x in terms.items() if x[0] >= 30}
    v["term.n30.count"] = len(freq)
    v["term.n30.plain_under_10pct"] = sum(1 for nn, m, p in freq.values() if p / nn < 0.10)
    plain_more = sorted(freq, key=lambda t: freq[t][1] / freq[t][0] - freq[t][2] / freq[t][0])[:12]
    v["term.n30.plain_more_examples_in_top12"] = all(t in plain_more for t in ("yawn", "trout", "hips"))

    if (st / "parts.txt").exists():  # written by package.sh; fewer than 128 parts is a smoke test
        v["terms.parts"] = int((st / "parts.txt").read_text())

    # vowel folding (paper/scripts/fold_check.py), when its output is there
    fc = st / "fold_check.json"
    if fc.exists():
        f = json.loads(fc.read_text())
        for k, x in f["share"].items():
            v[f"fold.{k}_pct"] = num(100 * x)
        v["fold.terms"] = f["counts"]["terms"]
    write(a.out, "terms", v)


if __name__ == "__main__":
    main()
