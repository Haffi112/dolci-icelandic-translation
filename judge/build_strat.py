#!/usr/bin/env python3
"""Pool for the MQM run (5 Dec 2026, user's design): an equal number of glossary/plain pairs per
domain, plus null pairs, each real item with the main run's stored term-bank lookup (CPU only; kept as
documentation, its output is judge/data/pool_strat.jsonl in the dataset).

Eligibility is that of build_pilot.py: the 100,000 plain-arm conversations, not Tool Use, at most
--max-chars English characters, ok in every arm involved, the two translations not identical.
Within each domain the pilot's items come first and the rest follow in a fresh random order, so the
first n items of a domain are a uniform random sample of its eligible pairs that contains the
pilot's (a random draw plus a random draw from the remainder is a random draw). The same holds for
the null items. run_pilot.py --per-domain takes the first n per domain by `order_key`.

    python3 judge/build_strat.py --pkg data --src <as build_pilot.py> --pilot <the pilot's selection.json> \
        --out pool_strat.jsonl
"""
import argparse, glob, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

from build_pilot import ECHO_RE, ID_RE, rows, turns


def lookup_of(r):
    lk = r.get("lookup") or {}
    return {"fields": lk.get("fields"), "n_shown": lk.get("n_shown"), "glossary_chars": lk.get("glossary_chars"),
            "results": [{k: t.get(k) for k in ("term", "general", "inside", "entries")} for t in lk.get("results", [])]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--pilot", required=True, help="the pilot's items as kind:id (selection.json \"items\")")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-chars", type=int, default=6000)
    ap.add_argument("--per-domain", type=int, default=260, help="items kept per domain (oversampled; selection is later)")
    ap.add_argument("--n-null", type=int, default=130)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--count-only", action="store_true")
    a = ap.parse_args()
    rng = random.Random(a.seed)
    log = Counter()
    pk = json.load(open(a.pilot))
    pk = pk["items"] if isinstance(pk, dict) else pk
    pilot_real = {x.split(":", 1)[1] for x in pk if x.startswith("real:")}
    pilot_null = {x.split(":", 1)[1] for x in pk if x.startswith("null:")}

    meta = {}
    src_files = sorted(glob.glob(f"{a.src}/dolci_plain_parts/part-*.jsonl"))
    for p in src_files:
        for line in rows(p):
            r = json.loads(line)
            meta[r["id"]] = (r["domain"], r.get("source"), r.get("chars") or 0)
    plain_ok = set()
    for p in sorted(glob.glob(f"{a.pkg}/plain/part-*.jsonl.gz")):
        for line in rows(p):
            r = json.loads(line)
            if r.get("status") == "ok":
                plain_ok.add(r["id"])
    by_dom = defaultdict(list)
    for i, (dom, _, ch) in meta.items():
        if dom != "Tool Use" and i in plain_ok and ch <= a.max_chars:
            by_dom[dom].append(i)
    elig = {d: len(v) for d, v in sorted(by_dom.items())}
    print("eligible per domain (before the main-run and identity checks):", elig, file=sys.stderr, flush=True)
    if a.count_only:
        print(json.dumps({"eligible": elig, "eligible_any_length": dict(Counter(
            d for i, (d, _, _) in meta.items() if d != "Tool Use" and i in plain_ok))}, indent=1))
        return

    v1_ok = set()
    for p in sorted(glob.glob(f"{a.src}/dolci_plain_v1_noend/part-*.jsonl")):
        for line in rows(p):
            r = json.loads(line)
            if r.get("status") == "ok" and not any(ECHO_RE.search(t["content"]) for t in turns(r.get("messages_is") or [])):
                v1_ok.add(r["id"])

    real_ids = []
    for d in sorted(by_dom):
        ids = sorted(by_dom[d])
        rng.shuffle(ids)
        ids = [i for i in ids if i in pilot_real] + [i for i in ids if i not in pilot_real]
        real_ids += ids[: int(a.per_domain * 1.1)]
    nulls = sorted(i for v in by_dom.values() for i in v if i in v1_ok)
    rng.shuffle(nulls)
    null_ids = ([i for i in nulls if i in pilot_null] + [i for i in nulls if i not in pilot_null])[: int(a.n_null * 1.15)]
    want = set(real_ids) | set(null_ids)

    en, plain, v1, main_, lk = {}, {}, {}, {}, {}
    for p in src_files:
        for line in rows(p):
            m = ID_RE.match(line)
            if m and m.group(1) in want:
                r = json.loads(line)
                en[r["id"]] = turns(r["messages"])
    for p in sorted(glob.glob(f"{a.pkg}/plain/part-*.jsonl.gz")):
        for line in rows(p):
            m = ID_RE.match(line)
            if m and m.group(1) in want:
                r = json.loads(line)
                if r.get("status") == "ok":
                    plain[r["id"]] = turns(r["messages_is"])
    null_set, real_set = set(null_ids), set(real_ids)
    for p in sorted(glob.glob(f"{a.src}/dolci_plain_v1_noend/part-*.jsonl")):
        for line in rows(p):
            m = ID_RE.match(line)
            if m and m.group(1) in null_set:
                r = json.loads(line)
                if r.get("status") == "ok":
                    v1[r["id"]] = turns(r["messages_is"])
    for p in sorted(glob.glob(f"{a.pkg}/auto/part-*.jsonl.gz")):
        for line in rows(p):
            m = ID_RE.match(line)
            if m and m.group(1) in want:
                r = json.loads(line)
                if r.get("status") == "ok":  # the term list is shown for null items too, as in prompts j2/j3
                    lk[r["id"]] = lookup_of(r)
                    if r["id"] in real_set:
                        main_[r["id"]] = turns(r["messages_is"])
        print(p, len(main_), file=sys.stderr, flush=True)

    def same(x, y):
        return [t["content"].strip() for t in x] == [t["content"].strip() for t in y]

    out, rank = [], Counter()
    for kind, ids, arms in (("real", real_ids, ("glossary", "plain")), ("null", null_ids, ("plain", "plain_v1"))):
        for i in ids:
            dom, source, ch = meta[i]
            cap = a.per_domain if kind == "real" else a.n_null
            key = dom if kind == "real" else "null"
            if rank[key] >= cap:
                continue
            x = main_.get(i) if kind == "real" else plain.get(i)
            y = plain.get(i) if kind == "real" else v1.get(i)
            if x is None or y is None or i not in en:
                log[f"{kind}_missing"] += 1
                continue
            if len(x) != len(en[i]) or len(y) != len(en[i]):
                log[f"{kind}_turn_mismatch"] += 1
                continue
            if same(x, y):
                log[f"{kind}_identical"] += 1
                continue
            rec = {"item": f"{kind}:{i}", "kind": kind, "id": i, "domain": dom, "source": source, "en_chars": ch,
                   "order_key": rank[key], "in_pilot": i in (pilot_real if kind == "real" else pilot_null), "arms": list(arms), "en": en[i], "x": x, "y": y}
            if i not in lk:
                log[f"{kind}_no_lookup"] += 1
                continue
            rec["lookup"] = lk[i]
            out.append(rec)
            rank[key] += 1

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log_out = {"counts": dict(log), "eligible_per_domain": elig, "kept": dict(rank),
               "pilot_kept": dict(Counter(("null" if r["kind"] == "null" else r["domain"]) for r in out if r["in_pilot"])),
               "max_chars": a.max_chars, "seed": a.seed}
    Path(a.out).with_suffix(".log.json").write_text(json.dumps(log_out, indent=1))
    print(json.dumps(log_out, indent=1))


if __name__ == "__main__":
    main()
