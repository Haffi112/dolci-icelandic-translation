#!/usr/bin/env python3
"""Statistics for the paper, from the final package (11 Nov 2026). CPU only.

Reads the package downloaded into data/ (reproduce/download.py --with-package):

    python3 paper/scripts/paper_stats.py --pkg data --out outputs/paper_stats --procs 2

What it measures
1. The main run (`auto/`), every ok row: turns, characters and words of the
   Icelandic, tokens per call, the lookup (terms found and shown, glossary
   length, the guessed fields), the stored per-term outcome (`terminology`),
   brackets "(e. ...)", and what the clean-up and the repair call did.
2. The paired rows: every id that is ok in both arms. For each term the main
   run's glossary showed with a whole entry, does one of the shown Icelandic
   words appear in the translation? Both arms are scored with the same function
   (`harness/terminology.py: document`) on the same terms and the full
   `messages_is`, so the plain arm, which never saw the glossary, shows what the
   model writes without help. This is the pilot's adoption measure at scale.
   Terms are split into "general" (a single word that is an acronym or occurs
   in more than 0.3% of Dolci conversations) and "specific" (the rest).
3. A sample of paired rows where a specific term differs, for reading.
"""
import argparse, glob, gzip, json, os, random, sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "harness"), str(ROOT / "termbank")]
from terminology import document  # noqa: E402

BANK = ("bank", "bank+bracket")
TOOL_ROLES = ("tool", "function", "ipython")


def text_of(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False)


def row_shape(msgs):
    turns = len(msgs)
    chars = words = 0
    for m in msgs:
        t = text_of(m.get("content"))
        chars += len(t)
        words += len(t.split())
    return turns, chars, words


def n_glosses(r):
    return sum(len(t) for t in (r.get("glosses") or []))


def bucket_plain(pkg, out):
    """Plain ok rows, written to one file per main-run part (by row id)."""
    import hashlib
    d = Path(out) / "plain_by_part"
    d.mkdir(parents=True, exist_ok=True)
    fhs = {}
    st = Counter()
    for f in sorted(glob.glob(f"{pkg}/plain/part-*.jsonl.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                st["rows"] += 1
                st[r["status"]] += 1
                if r["status"] != "ok":
                    continue
                part = int(hashlib.blake2b(r["id"].encode(), digest_size=4).hexdigest(), 16) % 128
                if part not in fhs:
                    fhs[part] = open(d / f"part-{part:04d}.jsonl", "w", encoding="utf-8")
                keep = {k: r.get(k) for k in ("id", "domain", "messages_is", "glosses", "calls")}
                fhs[part].write(json.dumps(keep, ensure_ascii=False) + "\n")
    for fh in fhs.values():
        fh.close()
    return dict(st)


def new_acc():
    return {
        "dom": defaultdict(Counter),          # per domain: rows, turns, chars, words, tokens, ...
        "fields_top": Counter(), "n_fields": Counter(),
        "shown_hist": Counter(), "gloss_hist": Counter(),
        "outcome": {"general": Counter(), "specific": Counter()},
        "outcome_dom": defaultdict(Counter),   # domain -> outcome of specific terms
        "pair": {"rows": 0, "dom": defaultdict(Counter),
                 "main": {"general": Counter(), "specific": Counter()},
                 "plain": {"general": Counter(), "specific": Counter()},
                 "both": Counter()},           # specific terms: (main bank?, plain bank?)
        "per_term": {},                        # specific term -> [n, main_bank, plain_bank, Counter(used)]
        "samples": [],
        "turn_hist": Counter(), "chars_hist": Counter(),
    }


def bucket(n, edges):
    for e in edges:
        if n <= e:
            return e
    return "more"


def do_part(args):
    pkg, out, part, seed = args
    rnd = random.Random(seed + part)
    acc = new_acc()
    plain = {}
    pf = Path(out) / "plain_by_part" / f"part-{part:04d}.jsonl"
    if pf.exists():
        for line in pf.open(encoding="utf-8"):
            r = json.loads(line)
            plain[r["id"]] = r
    with gzip.open(f"{pkg}/auto/part-{part:04d}.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["status"] != "ok":
                continue
            dom = r.get("domain") or "?"
            D = acc["dom"][dom]
            msgs = r.get("messages_is") or []
            turns, chars, words = row_shape(msgs)
            D["rows"] += 1
            D["turns"] += turns
            D["chars"] += chars
            D["words"] += words
            D["user_turns"] += sum(1 for m in msgs if m.get("role") == "user")
            D["tool_turns"] += sum(1 for m in msgs if m.get("role") in TOOL_ROLES)
            acc["turn_hist"][bucket(turns, (2, 3, 4, 6, 10, 20, 50))] += 1
            acc["chars_hist"][bucket(chars, (500, 1000, 2000, 4000, 8000, 16000, 32000, 64000))] += 1
            calls = r.get("calls") or []
            D["calls"] += len(calls)
            D["multi_call_rows"] += len(calls) > 1
            for c in calls:
                D["prompt_tok"] += c.get("prompt") or 0
                D["completion_tok"] += c.get("completion") or 0
                D["reasoning_tok"] += c.get("reasoning") or 0
            pp = r.get("postprocess") or {}
            D["repair_rows"] += any(a.get("repair") for a in pp.get("per_attempt") or [])
            D["invisible_rows"] += (pp.get("invisible_removed") or 0) > 0
            D["glosses_removed"] += len(pp.get("glosses_removed") or [])
            g = n_glosses(r)
            D["glosses"] += g
            D["rows_with_gloss"] += g > 0
            acc["gloss_hist"][bucket(g, (0, 1, 2, 4, 8, 16))] += 1
            lk = r.get("lookup") or {}
            D["n_found"] += lk.get("n_found") or 0
            D["n_shown"] += lk.get("n_shown") or 0
            D["glossary_chars"] += lk.get("glossary_chars") or 0
            D["rows_no_terms"] += (lk.get("n_shown") or 0) == 0
            acc["shown_hist"][bucket(lk.get("n_shown") or 0, (0, 5, 10, 20, 40, 80, 160))] += 1
            fields = lk.get("fields") or []
            acc["n_fields"][len(fields)] += 1
            if fields:
                acc["fields_top"][fields[0]] += 1
            results = lk.get("results") or []
            terms = r.get("terminology") or []
            for res, t in zip(results, terms):
                kind = "general" if res.get("general") else "specific"
                acc["outcome"][kind][t["outcome"]] += 1
                if kind == "specific":
                    acc["outcome_dom"][dom][t["outcome"]] += 1
            # the paired comparison
            p = plain.get(r["id"])
            if p is None or not results:
                continue
            P = acc["pair"]
            P["rows"] += 1
            pd = P["dom"][dom]
            pd["rows"] += 1
            pmsgs = p.get("messages_is") or []
            pc = row_shape(pmsgs)[1]
            pd["main_chars"] += chars
            pd["plain_chars"] += pc
            pd["main_glosses"] += g
            pd["plain_glosses"] += n_glosses(p)
            # Tool Use turns can have content None or a list: score the text of every turn, both arms alike
            dm = document(results, [{"content": text_of(m.get("content"))} for m in msgs], r.get("glosses"))
            dp = document(results, [{"content": text_of(m.get("content"))} for m in pmsgs], p.get("glosses"))
            differ = []
            for res, a, b in zip(results, dm, dp):
                if not a["offered"] or (a["offered"][0].get("is") or "").startswith("„"):
                    continue  # partial-only entries and keep-in-English decisions are not scored
                kind = "general" if res.get("general") else "specific"
                P["main"][kind][a["outcome"]] += 1
                P["plain"][kind][b["outcome"]] += 1
                if kind != "specific":
                    continue
                ma, pb = a["outcome"] in BANK, b["outcome"] in BANK
                P["both"][f"main={int(ma)} plain={int(pb)}"] += 1
                pd["spec_terms"] += 1
                pd["spec_main_bank"] += ma
                pd["spec_plain_bank"] += pb
                key = res["term"].lower()
                e = acc["per_term"].setdefault(key, [0, 0, 0, Counter()])
                e[0] += 1
                e[1] += ma
                e[2] += pb
                if a["used"]:
                    e[3][a["used"]] += 1
                if ma != pb:
                    differ.append({"term": res["term"], "offered": [o.get("is") for o in a["offered"]],
                                   "main": a["outcome"], "main_used": a["used"],
                                   "plain": b["outcome"], "plain_used": b["used"]})
            if differ and rnd.random() < 0.01:
                acc["samples"].append({"id": r["id"], "domain": dom, "fields": fields, "differ": differ,
                                       "main": msgs, "plain": pmsgs})
    # keep the per-term table small: only terms seen at least 5 times in this part are exact,
    # the rest are merged by the caller anyway
    acc["per_term"] = {k: [v[0], v[1], v[2], dict(v[3].most_common(3))] for k, v in acc["per_term"].items()}
    return acc


def merge(a, b):
    for dom, c in b["dom"].items():
        a["dom"][dom].update(c)
    for k in ("fields_top", "n_fields", "shown_hist", "gloss_hist", "turn_hist", "chars_hist"):
        a[k].update(b[k])
    for kind in ("general", "specific"):
        a["outcome"][kind].update(b["outcome"][kind])
        for arm in ("main", "plain"):
            a["pair"][arm][kind].update(b["pair"][arm][kind])
    for dom, c in b["outcome_dom"].items():
        a["outcome_dom"][dom].update(c)
    a["pair"]["rows"] += b["pair"]["rows"]
    a["pair"]["both"].update(b["pair"]["both"])
    for dom, c in b["pair"]["dom"].items():
        a["pair"]["dom"][dom].update(c)
    for k, v in b["per_term"].items():
        e = a["per_term"].setdefault(k, [0, 0, 0, Counter()])
        e[0] += v[0]
        e[1] += v[1]
        e[2] += v[2]
        e[3].update(v[3])
    a["samples"].extend(b["samples"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--parts", type=int, default=128)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plain_status = bucket_plain(a.pkg, a.out)
    print("plain:", plain_status, flush=True)
    acc = new_acc()
    with Pool(a.procs) as pool:
        for i, b in enumerate(pool.imap_unordered(do_part, [(a.pkg, a.out, p, a.seed) for p in range(a.parts)])):
            merge(acc, b)
            if i % 16 == 15:
                print(f"{i + 1} parts, {sum(c['rows'] for c in acc['dom'].values())} ok rows", flush=True)
    per_term = sorted(([k, *v[:3], dict(Counter(v[3]).most_common(3))] for k, v in acc["per_term"].items()),
                      key=lambda x: -int(x[1]))
    res = {
        "plain_status": plain_status,
        "domains": {k: dict(v) for k, v in sorted(acc["dom"].items())},
        "fields_top": dict(acc["fields_top"].most_common()),
        "n_fields": dict(acc["n_fields"]),
        "shown_hist": {str(k): v for k, v in acc["shown_hist"].items()},
        "gloss_hist": {str(k): v for k, v in acc["gloss_hist"].items()},
        "turn_hist": {str(k): v for k, v in acc["turn_hist"].items()},
        "chars_hist": {str(k): v for k, v in acc["chars_hist"].items()},
        "outcome": {k: dict(v) for k, v in acc["outcome"].items()},
        "outcome_specific_by_domain": {k: dict(v) for k, v in sorted(acc["outcome_dom"].items())},
        "pair": {"rows": acc["pair"]["rows"],
                 "main": {k: dict(v) for k, v in acc["pair"]["main"].items()},
                 "plain": {k: dict(v) for k, v in acc["pair"]["plain"].items()},
                 "both_specific": dict(acc["pair"]["both"]),
                 "by_domain": {k: dict(v) for k, v in sorted(acc["pair"]["dom"].items())}},
        "n_specific_terms_distinct": len(per_term),
    }
    Path(a.out, "paper_stats.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    with open(Path(a.out, "per_term_specific.tsv"), "w", encoding="utf-8") as f:
        f.write("term\tn\tmain_bank\tplain_bank\tmain_used_top3\n")
        for t, n, m, p, used in per_term:
            f.write(f"{t}\t{n}\t{m}\t{p}\t{json.dumps(used, ensure_ascii=False)}\n")
    with open(Path(a.out, "samples_differ.jsonl"), "w", encoding="utf-8") as f:
        for s in acc["samples"]:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print("done", json.dumps(res["pair"]["main"]), json.dumps(res["pair"]["plain"]), flush=True)


if __name__ == "__main__":
    main()
