#!/usr/bin/env python3
"""Summarise a judge run: cost, reliability, position consistency, arm preference, the null
control and agreement between judges.

    python3 judge/analyze.py judge/runs/pilot_j1        # writes summary.md and summary.json there

Per call, a verdict ("A", "B", "tie") is mapped to the arm it favours. Per item and judge, the
two orders give a score for the item's first arm (glossary in `real` items, the final plain arm
in `null` items): 1 for a win, 0.5 for a tie, 0 for a loss, averaged over the two orders. The
item's outcome is first arm / second arm / tie by that score (0.5 = tie, so orders that
disagree outright cancel). Items count only when both orders were judged.
"""
import json, random, re, sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path


def arm_of(rec, key="overall"):
    v = rec["verdict"][key]
    return rec["a_arm"] if v == "A" else rec["b_arm"] if v == "B" else "tie"


def score(first, verdict_arm):
    return 0.5 if verdict_arm == "tie" else 1.0 if verdict_arm == first else 0.0


def boot_ci(xs, n=2000, seed=1):
    if not xs:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    ms = sorted(sum(rng.choice(xs) for _ in xs) / len(xs) for _ in range(n))
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def kappa(pairs):
    if not pairs:
        return float("nan")
    po = sum(a == b for a, b in pairs) / len(pairs)
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / len(pairs) ** 2
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = sum(xs) / n, sum(ys) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sx = sum((x - mx) ** 2 for x in xs) ** 0.5
    sy = sum((y - my) ** 2 for y in ys) ** 0.5
    return sxy / (sx * sy) if sx and sy else float("nan")


def main():
    run = Path(sys.argv[1])
    recs = [json.loads(l) for l in (run / "results.jsonl").open()]
    for extra in sys.argv[2:]:  # "path/results.jsonl:judge" adds another run's calls by that judge
        path, _, judge = extra.rpartition(":")
        recs += [r for r in map(json.loads, open(path)) if r["judge"] == judge]
    judges = list(dict.fromkeys(r["judge"] for r in recs))
    out, md = {}, []

    by = defaultdict(dict)  # (judge, item) -> {order: rec}
    for r in recs:
        by[(r["judge"], r["item"])][r["order"]] = r

    md.append(f"# Judge run `{run.name}`\n")
    md.append("## Cost and reliability\n")
    md.append("| judge | calls | ok | parse fail | refusal | error | cost $ | $/call | prompt tok | output tok | reasoning tok | latency s |")
    md.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for j in judges:
        rs = [r for r in recs if r["judge"] == j]
        st = Counter(r["status"] for r in rs)
        us = [r["usage"] for r in rs if r.get("usage")]
        cost = sum(u["cost"] for u in us)
        mean = lambda k: sum(u[k] for u in us) / len(us) if us else float("nan")  # noqa: E731
        lat = [r["latency_s"] for r in rs if r.get("latency_s")]
        out[j] = {"calls": len(rs), "status": dict(st), "cost": cost, "cost_per_call": cost / len(us) if us else None,
                  "prompt_tok": mean("prompt"), "output_tok": mean("completion"), "reasoning_tok": mean("reasoning"),
                  "cost_reported_share": sum(u.get("cost_reported", False) for u in us) / len(us) if us else None}
        md.append(f"| {j} | {len(rs)} | {st['ok']} | {st['parse_fail']} | {st['refusal']} | {st['error']} | {cost:.3f} | "
                  f"{out[j]['cost_per_call'] or 0:.4f} | {mean('prompt'):.0f} | {mean('completion'):.0f} | "
                  f"{mean('reasoning'):.0f} | {sum(lat) / len(lat) if lat else float('nan'):.1f} |")

    outcome = defaultdict(dict)  # judge -> item -> ("first"/"second"/"tie", score, kind, domain)
    md.append("\n## Position and consistency (items with both orders judged)\n")
    md.append("| judge | items | same verdict both orders | picks position A (of decisive calls) | tie share (calls) |")
    md.append("|---|---|---|---|---|")
    for j in judges:
        same = n = 0
        calls = [r for r in recs if r["judge"] == j and r["status"] == "ok"]
        dec = [r for r in calls if r["verdict"]["overall"] != "tie"]
        for (jj, item), od in by.items():
            if jj != j or not all(o in od and od[o]["status"] == "ok" for o in ("xy", "yx")):
                continue
            n += 1
            a1, a2 = arm_of(od["xy"]), arm_of(od["yx"])
            same += a1 == a2
            first = od["xy"]["a_arm"]
            s = (score(first, a1) + score(first, a2)) / 2
            t = (score(first, arm_of(od["xy"], "terminology")) + score(first, arm_of(od["yx"], "terminology"))) / 2
            errs = {od["xy"]["a_arm"]: [od["xy"]["verdict"]["errors_a"], od["yx"]["verdict"]["errors_b"]],
                    od["xy"]["b_arm"]: [od["xy"]["verdict"]["errors_b"], od["yx"]["verdict"]["errors_a"]]}
            outcome[j][item] = {"res": "first" if s > 0.5 else "second" if s < 0.5 else "tie", "s": s, "t": t,
                                "kind": od["xy"]["kind"], "domain": od["xy"]["domain"], "errs": errs,
                                "first": first, "second": od["xy"]["b_arm"]}
        out[j].update(items=n, consistency=same / n if n else None,
                      pos_a=sum(r["verdict"]["overall"] == "A" for r in dec) / len(dec) if dec else None,
                      tie_calls=1 - len(dec) / len(calls) if calls else None)
        md.append(f"| {j} | {n} | {out[j]['consistency'] or 0:.0%} | {out[j]['pos_a'] or 0:.0%} | {out[j]['tie_calls'] or 0:.0%} |")

    for kind, first_name in (("real", "glossary"), ("null", "plain (final)")):
        md.append(f"\n## {kind} items: preference for the {first_name} arm\n")
        md.append("Score: mean over items of the two-order score (1 = always the first arm, 0.5 = no preference). "
                  "Outcome counts use the per-item score.\n")
        md.append("| judge | items | overall score [95% CI] | wins / ties / losses | terminology score | major errors: first arm | second arm |")
        md.append("|---|---|---|---|---|---|---|")
        for j in judges:
            its = [v for v in outcome[j].values() if v["kind"] == kind]
            if not its:
                continue
            ss, ts = [v["s"] for v in its], [v["t"] for v in its]
            c = Counter(v["res"] for v in its)
            lo, hi = boot_ci(ss)
            maj = lambda arm_key: sum(e == "major" for v in its for e in v["errs"][v[arm_key]]) / (2 * len(its))  # noqa: E731
            out[j][kind] = {"n": len(its), "score": sum(ss) / len(ss), "ci": [lo, hi], "wins": c["first"],
                            "ties": c["tie"], "losses": c["second"], "term_score": sum(ts) / len(ts),
                            "major_first": maj("first"), "major_second": maj("second")}
            md.append(f"| {j} | {len(its)} | {sum(ss) / len(ss):.3f} [{lo:.3f}, {hi:.3f}] | {c['first']} / {c['tie']} / {c['second']} | "
                      f"{sum(ts) / len(ts):.3f} | {maj('first'):.1%} | {maj('second'):.1%} |")

    md.append("\n## Agreement between judges (real items, per-item outcome: glossary / plain / tie)\n")
    md.append("| judge pair | items | agreement | Cohen's kappa | score correlation (Pearson, 5 levels) |")
    md.append("|---|---|---|---|---|")
    out["agreement"] = {}
    for j1, j2 in combinations(judges, 2):
        common = [i for i in outcome[j1] if i in outcome[j2] and outcome[j1][i]["kind"] == "real"]
        pairs = [(outcome[j1][i]["res"], outcome[j2][i]["res"]) for i in common]
        if not pairs:
            continue
        agr = sum(a == b for a, b in pairs) / len(pairs)
        k = kappa(pairs)
        r = pearson([outcome[j1][i]["s"] for i in common], [outcome[j2][i]["s"] for i in common])
        out["agreement"][f"{j1}~{j2}"] = {"n": len(pairs), "agreement": agr, "kappa": k, "pearson": r}
        md.append(f"| {j1} ~ {j2} | {len(pairs)} | {agr:.0%} | {k:.2f} | {r:.2f} |")

    strong = [j for j in ("sonnet-low", "opus-low", "fable-low") if j in judges]
    if len(strong) >= 3:
        md.append("\n## Agreement with a two-judge consensus (real items)\n")
        md.append("Every judge is compared with the consensus of each pair of strong judges (" + ", ".join(strong) +
                  ") that does not include it: the pair's mean two-order score, read as glossary (> 0.5), plain (< 0.5) "
                  "or tie. Values are means over those pairs (three pairs for the Haiku settings, one for a strong judge), "
                  "so every judge faces a reference of the same size.\n")
        md.append("| judge | pairs | items | agreement | kappa | score correlation |")
        md.append("|---|---|---|---|---|---|")
        out["consensus"] = {}
        for j in judges:
            rows = []
            for ref in combinations([s for s in strong if s != j], 2):
                common = [i for i in outcome[j] if outcome[j][i]["kind"] == "real" and all(i in outcome[s] for s in ref)]
                if not common:
                    continue
                cs = {i: sum(outcome[s][i]["s"] for s in ref) / 2 for i in common}
                cres = {i: "first" if v > 0.5 else "second" if v < 0.5 else "tie" for i, v in cs.items()}
                pairs = [(outcome[j][i]["res"], cres[i]) for i in common]
                rows.append((len(common), sum(a == b for a, b in pairs) / len(pairs), kappa(pairs),
                             pearson([outcome[j][i]["s"] for i in common], [cs[i] for i in common])))
            if not rows:
                continue
            m = [sum(r[k] for r in rows) / len(rows) for k in range(4)]
            out["consensus"][j] = {"pairs": len(rows), "n": m[0], "agreement": m[1], "kappa": m[2], "pearson": m[3]}
            md.append(f"| {j} | {len(rows)} | {m[0]:.0f} | {m[1]:.0%} | {m[2]:.2f} | {m[3]:.2f} |")

    # what the reasons cite: English left in the text, by the arm the call favoured (real items)
    eng = re.compile(r"\bin English|English (?:term|word|phrase|loan|name)|untranslated|not translated|left .{0,30}English"
                     r"|á ensku|enskt? (?:orð|heiti|hugtak)|óþýdd|óþýtt", re.I)
    md.append("\n## Reasons that cite English left in the text (real items, decisive calls)\n")
    md.append("| judge | calls favouring glossary | of which cite English | calls favouring plain | of which cite English |")
    md.append("|---|---|---|---|---|")
    for j in judges:
        cs = [r for r in recs if r["judge"] == j and r["status"] == "ok" and r["kind"] == "real" and r["verdict"]["overall"] != "tie"]
        g = [r for r in cs if arm_of(r) == "glossary"]
        p = [r for r in cs if arm_of(r) == "plain"]
        ge = sum(bool(eng.search(r["verdict"].get("reason", ""))) for r in g)
        pe = sum(bool(eng.search(r["verdict"].get("reason", ""))) for r in p)
        md.append(f"| {j} | {len(g)} | {ge} ({ge / len(g):.0%}) | {len(p)} | {pe} ({pe / len(p):.0%}) |" if g and p
                  else f"| {j} | {len(g)} | {ge} | {len(p)} | {pe} |")

    ws_j = [j for j in judges if any("wrong_sense_a" in (r.get("verdict") or {}) for r in recs if r["judge"] == j)]
    if ws_j:
        md.append("\n## Wrong-sense uses of term-list entries (prompt j2)\n")
        md.append("Per translation and call: the judge's count of term-list entries used in a sense that does not fit.\n")
        md.append("| judge | kind | first arm: mean count | first arm: share with >= 1 | second arm: mean count | second arm: share with >= 1 |")
        md.append("|---|---|---|---|---|---|")
        for j in ws_j:
            for kind in ("real", "null"):
                cs = [r for r in recs if r["judge"] == j and r["status"] == "ok" and r["kind"] == kind]
                if not cs:
                    continue
                first = "glossary" if kind == "real" else "plain"
                def ws(r, armname):
                    v = r["verdict"]
                    return v["wrong_sense_a"] if r["a_arm"] == armname else v["wrong_sense_b"]
                f = [ws(r, first) for r in cs]
                sec = [ws(r, r["b_arm"] if r["a_arm"] == first else r["a_arm"]) for r in cs]
                md.append(f"| {j} | {kind} | {sum(f) / len(f):.2f} | {sum(x > 0 for x in f) / len(f):.0%} | "
                          f"{sum(sec) / len(sec):.2f} | {sum(x > 0 for x in sec) / len(sec):.0%} |")

    md.append("\n## Real items by domain: glossary score per judge\n")
    doms = sorted({v["domain"] for j in judges for v in outcome[j].values() if v["kind"] == "real"})
    md.append("| domain | " + " | ".join(judges) + " |")
    md.append("|---|" + "---|" * len(judges))
    for d in doms:
        cells = []
        for j in judges:
            ss = [v["s"] for v in outcome[j].values() if v["kind"] == "real" and v["domain"] == d]
            cells.append(f"{sum(ss) / len(ss):.2f} (n={len(ss)})" if ss else "")
        md.append(f"| {d} | " + " | ".join(cells) + " |")

    (run / "summary.md").write_text("\n".join(md) + "\n")
    (run / "summary.json").write_text(json.dumps(out, indent=1, default=str))
    print("\n".join(md))


if __name__ == "__main__":
    main()
