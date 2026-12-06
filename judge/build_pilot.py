#!/usr/bin/env python3
"""Build the pool of translation pairs for the LLM-judge pilot (CPU only; kept as documentation, its output is judge/data/pool.jsonl in the dataset).

Two kinds of item, each the same Dolci conversation translated twice:
  real: the glossary arm (main run, `auto`) against the plain arm (`plain`);
  null: the plain arm against the cancelled first plain job (`dolci_plain_v1_noend`), whose
        prompt differed only in the end-of-conversation line. A judge should split these
        evenly or call them ties; how far it does not is the noise floor of its preferences.

Candidates: the 100,000 plain-arm conversations, not Tool Use (the machinery is copied
byte-identical, so the judge would mostly read JSON), at most --max-chars English characters,
ok in every arm involved, and the two translations not identical. Each item gets a random
order key, so any selection is reproducible (run_pilot.py picks per-domain quotas in that order).

    python3 judge/build_pilot.py --pkg data --src <English sources and the first plain job> --out pool.jsonl
"""
import argparse, glob, gzip, json, random, re, sys
from collections import Counter
from pathlib import Path

# the cancelled job's leak: our closing instruction translated into a turn (ECHO_RE of the run's harness/translate.py, archived in the dataset's code/dolci_code.tgz)
ECHO_RE = re.compile(r"USER:/ASSISTANT:|NOTANDI:/AÐSTOÐ|Þýddu samtalið|Skilaðu (?:aðeins|allri) þýðingunni"
                     r"|Skilaðu aftur (?:allri |heildar)?þýðingunni|afrituð úr (?:frumtextanum|upprunanum)"
                     r"|orðalista ===|end of glossary ===|Íðorðabank|=== (?:end of conversation|lok samtals)")
ID_RE = re.compile(r'^\{"id": "([^"]+)"')


def rows(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield line


def text_of(c):
    if c is None:
        return ""
    if isinstance(c, str):
        return c
    return "\n".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in c)


def turns(msgs):
    return [{"role": m.get("role"), "content": text_of(m.get("content"))} for m in msgs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-chars", type=int, default=6000)
    ap.add_argument("--n-real", type=int, default=1200, help="pool size; selection happens later")
    ap.add_argument("--n-null", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261205)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    log = Counter()

    # 1. English sources: id, domain, length (first pass keeps no text)
    meta = {}
    src_files = sorted(glob.glob(f"{a.src}/dolci_plain_parts/part-*.jsonl"))
    for p in src_files:
        for line in rows(p):
            r = json.loads(line)
            meta[r["id"]] = (r["domain"], r.get("source"), r.get("chars") or 0)
    log["english_rows"] = len(meta)

    # 2. plain arm (final package): ok ids
    plain_ok = set()
    for p in sorted(glob.glob(f"{a.pkg}/plain/part-*.jsonl.gz")):
        for line in rows(p):
            r = json.loads(line)
            if r.get("status") == "ok":
                plain_ok.add(r["id"])
    log["plain_ok"] = len(plain_ok)

    # 3. first plain job: ok and clean ids
    v1_ok = set()
    for p in sorted(glob.glob(f"{a.src}/dolci_plain_v1_noend/part-*.jsonl")):
        for line in rows(p):
            r = json.loads(line)
            if r.get("status") != "ok":
                continue
            if any(ECHO_RE.search(t["content"]) for t in turns(r.get("messages_is") or [])):
                log["v1_leaked"] += 1
                continue
            v1_ok.add(r["id"])
    log["v1_clean"] = len(v1_ok)

    cand = [i for i, (dom, _, _) in meta.items() if dom != "Tool Use" and i in plain_ok]
    log["cand_not_tooluse"] = len(cand)
    short = [i for i in cand if meta[i][2] <= a.max_chars]
    log["cand_short"] = len(short)
    rng.shuffle(short)
    # oversample: some will be identical or fail in the main run
    real_ids = short[: int(a.n_real * 1.15)]
    null_ids = [i for i in short if i in v1_ok][: int(a.n_null * 1.15)]
    want = set(real_ids) | set(null_ids)

    # 4. texts for the wanted ids
    en, plain, v1, main_ = {}, {}, {}, {}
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
    null_set = set(null_ids)
    for p in sorted(glob.glob(f"{a.src}/dolci_plain_v1_noend/part-*.jsonl")):
        for line in rows(p):
            m = ID_RE.match(line)
            if m and m.group(1) in null_set:
                r = json.loads(line)
                if r.get("status") == "ok":
                    v1[r["id"]] = turns(r["messages_is"])
    real_set = set(real_ids)
    for p in sorted(glob.glob(f"{a.pkg}/auto/part-*.jsonl.gz")):
        for line in rows(p):
            m = ID_RE.match(line)
            if m and m.group(1) in real_set:
                r = json.loads(line)
                if r.get("status") == "ok":
                    main_[r["id"]] = turns(r["messages_is"])
        print(p, len(main_), file=sys.stderr, flush=True)

    def same(x, y):
        return [t["content"].strip() for t in x] == [t["content"].strip() for t in y]

    out = []
    for kind, ids, arms in (("real", real_ids, ("glossary", "plain")), ("null", null_ids, ("plain", "plain_v1"))):
        n = a.n_real if kind == "real" else a.n_null
        k = 0
        for i in ids:
            if k >= n:
                break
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
            dom, source, ch = meta[i]
            out.append({"item": f"{kind}:{i}", "kind": kind, "id": i, "domain": dom, "source": source,
                        "en_chars": ch, "order_key": rng.random(), "arms": list(arms),
                        "en": en[i], "x": x, "y": y})
            k += 1
        log[f"{kind}_items"] = k

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    by = Counter((r["kind"], r["domain"]) for r in out)
    log_out = {"counts": dict(log), "by_kind_domain": {f"{k}|{d}": v for (k, d), v in sorted(by.items())},
               "max_chars": a.max_chars, "seed": a.seed}
    Path(a.out).with_suffix(".log.json").write_text(json.dumps(log_out, indent=1))
    print(json.dumps(log_out, indent=1))


if __name__ == "__main__":
    main()
