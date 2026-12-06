#!/usr/bin/env python3
"""Is the vowel folding of the term measure needed? (paper TODO, 6 Dec 2026). CPU only.

The measure (harness/terminology.py) matches a shown Icelandic word on the stems of its words,
the first max(4, n - 2) letters, after folding á, æ and ö to a on both sides, so that þáttur
matches þætti and tala matches tölu. This script scores the paired rows of paper_stats.py twice,
with the folding and without it, on the same specific terms, and lists the translation word
forms that match only with the folding, for reading.

    python3 paper/scripts/fold_check.py --pkg data --plain outputs/paper_stats/plain_by_part \
        --out outputs/paper_stats/fold_check.json --procs 2
"""
import argparse, glob, gzip, json, re, sys
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "harness"))
import terminology as T  # noqa: E402
from paper_stats import text_of, BANK  # noqa: E402

FOLD = T.FOLD
NOFOLD = str.maketrans({})
ID_RE = re.compile(r'^\{"id": "([^"]+)"')


def score(results, msgs, glosses, fold):
    T.FOLD = fold  # stems() and present() read the module global at call time
    try:
        return T.document(results, [{"content": text_of(m.get("content"))} for m in msgs], glosses)
    finally:
        T.FOLD = FOLD


def fold_only_forms(used, msgs):
    """Translation words that match `used` only after folding: (shown word, form) pairs."""
    words = set(T.WORD.findall(" ".join(text_of(m.get("content")) for m in msgs).lower()))
    out = []
    for w in T.WORD.findall(used.lower()):
        s_f = w.translate(FOLD)[:max(4, len(w) - 2)]
        s_n = w[:max(4, len(w) - 2)]
        if any(x.startswith(s_n) for x in words):
            continue
        hits = sorted(x for x in words if x.translate(FOLD).startswith(s_f))
        if hits:
            out.append((w, hits[0]))
    return out


def do_part(args):
    pkg, plain_dir, part = args
    plain = {}
    pf = Path(plain_dir) / f"part-{part:04d}.jsonl"
    if pf.exists():
        for line in pf.open(encoding="utf-8"):
            r = json.loads(line)
            plain[r["id"]] = r
    c = Counter()
    forms = {"main": Counter(), "plain": Counter()}
    with gzip.open(f"{pkg}/auto/part-{part:04d}.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            m = ID_RE.match(line)
            if not m or m.group(1) not in plain:
                continue
            r = json.loads(line)
            if r["status"] != "ok":
                continue
            p = plain[r["id"]]
            results = (r.get("lookup") or {}).get("results") or []
            if not results:
                continue
            msgs, pmsgs = r.get("messages_is") or [], p.get("messages_is") or []
            arms = {}
            for fold_name, fold in (("fold", FOLD), ("nofold", NOFOLD)):
                arms[("main", fold_name)] = score(results, msgs, r.get("glosses"), fold)
                arms[("plain", fold_name)] = score(results, pmsgs, p.get("glosses"), fold)
            c["rows"] += 1
            for i, res in enumerate(results):
                a = arms[("main", "fold")][i]
                if not a["offered"] or (a["offered"][0].get("is") or "").startswith("„"):
                    continue  # as in paper_stats.py: partial-only entries and keep-in-English are not scored
                if res.get("general"):
                    continue
                c["terms"] += 1
                for arm, mm in (("main", msgs), ("plain", pmsgs)):
                    f = arms[(arm, "fold")][i]["outcome"] in BANK
                    n = arms[(arm, "nofold")][i]["outcome"] in BANK
                    c[f"{arm}_fold"] += f
                    c[f"{arm}_nofold"] += n
                    c[f"{arm}_fold_only"] += f and not n
                    c[f"{arm}_nofold_only"] += n and not f
                    if f and not n:
                        for pair in fold_only_forms(arms[(arm, "fold")][i]["used"], mm):
                            forms[arm][pair] += 1
    return c, {k: {f"{a} -> {b}": n for (a, b), n in v.most_common(400)} for k, v in forms.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--plain", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    parts = sorted(int(Path(p).name[5:9]) for p in glob.glob(f"{a.pkg}/auto/part-*.jsonl.gz"))
    total, forms = Counter(), {"main": Counter(), "plain": Counter()}
    with Pool(a.procs) as pool:
        for c, f in pool.imap_unordered(do_part, [(a.pkg, a.plain, p) for p in parts]):
            total.update(c)
            for k in forms:
                forms[k].update(f[k])
            print(total["rows"], file=sys.stderr, flush=True)
    t = total["terms"]
    res = {"counts": dict(total),
           "share": {f"{arm}_{fd}": total[f"{arm}_{fd}"] / t for arm in ("main", "plain") for fd in ("fold", "nofold")},
           "top_fold_only_forms": {k: dict(v.most_common(150)) for k, v in forms.items()}}
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(json.dumps({k: res[k] for k in ("counts", "share")}, indent=1))


if __name__ == "__main__":
    main()
