"""Automatic numbers for the pilot: reliability, tokens, cost, lookup behaviour,
glosses, and whether the Íðorðabankinn term ends up in the translation.

    python3 pilot/analyze.py            # prints tables, writes pilot/results/auto_metrics.json

None of this replaces the blind rating. It says what the systems did, not
whether the Icelandic is good.

Term adoption. For every term the lookup arm found in the bank, does one of the
Icelandic words offered appear in that model's translation? The no-lookup arm
of the same model is scored against the same list, so the difference is what
the lookup changed. Matching is on stems, because Icelandic inflects: each
word of an offered term must appear as a word starting with its first
max(4, len - 2) letters ("handhverfa" matches "handhverfur", "fylki" matches
"fylkið"). This misses stem-changing inflection (umlaut: "mörk" / "markanna")
and multi-word terms whose word order changes, so treat it as a lower bound.
"""
import argparse, json, re, statistics, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYSTEMS = ["kimi__lookup", "kimi__nolookup", "muse__lookup", "muse__nolookup"]
WORD = re.compile(r"[a-záðéíóúýþæö]+")


def last_by_id(path):
    out = {}
    if path.exists():
        for line in path.open(encoding="utf-8"):
            r = json.loads(line)
            out[r["id"]] = r
    return out


sys.path.append(str(HERE.parent / "harness"))
from terminology import present  # noqa: E402  (one definition of "the bank term was used")


def output_words(r):
    return set(WORD.findall(" ".join(t["content"] for t in r["messages_is"]).lower()))


def mean(xs):
    return statistics.mean(xs) if xs else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=HERE / "runs")
    ap.add_argument("--prompts", type=Path, default=HERE / "data" / "prompts.jsonl")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "auto_metrics.json")
    args = ap.parse_args()

    prompts = {json.loads(l)["id"]: json.loads(l) for l in args.prompts.open(encoding="utf-8")}
    runs = {s: last_by_id(args.runs / f"{s}.jsonl") for s in SYSTEMS}
    src_chars = {i: sum(len(m["content"]) for m in p["messages"]) for i, p in prompts.items()}
    report = {"n_prompts": len(prompts), "systems": {}}

    print(f"{'system':16}{'ok':>5}{'skip':>5}{'fail':>5}  {'$/ex':>7} {'in tok':>7} {'cached':>7} "
          f"{'out tok':>8} {'reason':>7} {'s/ex':>6}")
    for s in SYSTEMS:
        rs = [runs[s][i] for i in prompts if i in runs[s]]
        st = Counter(r["status"] for r in rs)
        ok = [r for r in rs if r["status"] == "ok"]
        calls = [r.get("calls", []) for r in rs]
        per = lambda f: mean([sum(c.get(f, 0) for c in cs) for cs in calls])
        d = {
            "status": dict(st),
            "cost_per_example": per("cost"),
            "prompt_tokens": per("prompt"),
            "cached_tokens": per("cached"),
            "completion_tokens": per("completion"),
            "reasoning_tokens": per("reasoning"),
            "latency_s": mean([r.get("latency_s", 0) for r in rs]),
            "cost_total": sum(c.get("cost", 0) for cs in calls for c in cs),
            "providers": dict(Counter(c.get("provider") for cs in calls for c in cs)),
            # tokens per 1,000 source characters, the unit the MN5 estimate scales from
            "per_1k_chars": {
                f: sum(c.get(f, 0) for r in ok for c in r["calls"]) / max(1, sum(src_chars[r["id"]] for r in ok)) * 1000
                for f in ("prompt", "cached", "completion", "reasoning")},
            "calls_per_example": mean([len(cs) for cs in calls]),
            "glosses_per_example": mean([sum(len(g) for g in r.get("glosses", [])) for r in ok]),
            "share_with_any_gloss": mean([1.0 if any(r.get("glosses", [])) and sum(len(g) for g in r["glosses"]) else 0.0 for r in ok]),
        }
        if "lookup" in s.split("__")[1] and s.endswith("__lookup"):
            lk = [r["lookup"] for r in rs if r.get("lookup")]
            d["lookup"] = {
                "terms_per_example": mean([l["n_terms"] for l in lk]),
                "hit_rate": sum(l["n_hit"] for l in lk) / max(1, sum(l["n_terms"] for l in lk)),
                "partial_rate": sum(l["n_partial"] for l in lk) / max(1, sum(l["n_terms"] for l in lk)),
                "miss_rate": sum(l["n_miss"] for l in lk) / max(1, sum(l["n_terms"] for l in lk)),
                "tool_result_chars": mean([l["tool_result_chars"] for l in lk]),
            }
        report["systems"][s] = d
        print(f"{s:16}{st['ok']:>5}{st['skip']:>5}{len(rs) - st['ok'] - st['skip']:>5}  "
              f"{d['cost_per_example']:>7.4f} {d['prompt_tokens']:>7.0f} {d['cached_tokens']:>7.0f} "
              f"{d['completion_tokens']:>8.0f} {d['reasoning_tokens']:>7.0f} {d['latency_s']:>6.1f}")

    print()
    for s in ("kimi__lookup", "muse__lookup"):
        l = report["systems"][s].get("lookup")
        if l:
            print(f"{s}: {l['terms_per_example']:.1f} terms looked up per example; "
                  f"hit {l['hit_rate']:.0%}, parts only {l['partial_rate']:.0%}, none {l['miss_rate']:.0%}; "
                  f"tool result {l['tool_result_chars']:.0f} chars")

    # term adoption and over-glossing, per model, both arms scored on the lookup arm's hits
    print(f"\n{'model':6}{'hit terms':>10}{'adopted, lookup':>17}{'adopted, no lookup':>20}"
          f"{'glossed despite hit':>21}")
    report["adoption"] = {}
    for m in ("kimi", "muse"):
        L, N = runs[f"{m}__lookup"], runs[f"{m}__nolookup"]
        n = a_l = a_n = paired = over = 0
        for i in prompts:
            rl, rn = L.get(i), N.get(i)
            if not rl or rl["status"] != "ok" or not rl.get("lookup"):
                continue
            wl = output_words(rl)
            wn = output_words(rn) if rn and rn["status"] == "ok" else None
            gl = {g.lower() for gs in rl.get("glosses", []) for g in gs}
            for t in rl["lookup"]["results"]:
                if not t["is"]:
                    continue
                n += 1
                a_l += any(present(x, wl) for x in t["is"])
                if wn is not None:
                    paired += 1
                    a_n += any(present(x, wn) for x in t["is"])
                over += t["term"].lower() in gl
        d = {"hit_terms": n, "adopted_lookup": a_l / max(1, n),
             "adopted_nolookup": a_n / max(1, paired), "glossed_despite_hit": over / max(1, n)}
        report["adoption"][m] = d
        print(f"{m:6}{n:>10}{d['adopted_lookup']:>17.0%}{d['adopted_nolookup']:>20.0%}"
              f"{d['glossed_despite_hit']:>21.0%}")

    # how often the four outputs coincide (merged on the rating page)
    same = Counter()
    for i in prompts:
        texts = {}
        for s in SYSTEMS:
            r = runs[s].get(i)
            if r and r["status"] == "ok":
                texts.setdefault(json.dumps([re.sub(r"\s+", " ", t["content"]).strip() for t in r["messages_is"]]), []).append(s)
        same[len(texts)] += 1
    report["distinct_translations_per_prompt"] = dict(sorted(same.items()))
    print(f"\ndistinct translations per prompt: {dict(sorted(same.items()))}")
    total = sum(d["cost_total"] for d in report["systems"].values())
    report["cost_total"] = total
    print(f"total spend ${total:.2f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
