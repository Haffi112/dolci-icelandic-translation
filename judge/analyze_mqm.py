#!/usr/bin/env python3
"""Analysis of an m1 (error-span) run: per-arm error profiles, scores, per-dimension preferences,
order stability, span validity, the null control, and corpus-wide figures reweighted by each
domain's share of the eligible pairs (equal allocation per domain in the sample).

    python3 judge/analyze_mqm.py judge/runs/mqm_m1 [--pool judge/data/pool_strat.jsonl] \
        [--weights judge/data/pool_strat.log.json] [--anchor judge/runs/pilot_j3/results.jsonl:opus-low-j3]

Only items judged in both orders count. A translation's per-item value is the mean over the two
calls (once shown as A, once as B). Preference scores: 1 when the judge prefers the item's first
arm (glossary for real items, the final plain arm for null items), 0.5 for a tie, mean of the
two orders. Intervals: 95% bootstrap over items, resampled within domain.
"""
import argparse, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_mqm as M  # noqa: E402

TOP = ["accuracy", "fluency", "terminology", "locale", "task", "code", "other"]


def load(path, judge=None):
    by = defaultdict(dict)
    calls = []
    for line in open(path):
        r = json.loads(line)
        if judge and r["judge"] != judge:
            continue
        calls.append(r)
        if r["status"] == "ok":
            by[r["item"]][r["order"]] = r
    return calls, {i: od for i, od in by.items() if "xy" in od and "yx" in od}


def text(turns):
    return "\n".join(t["content"] for t in turns)


def side(r, arm):
    return r["verdict"]["translation_a"] if r["a_arm"] == arm else r["verdict"]["translation_b"]


def pref(od, dim):
    first = od["xy"]["a_arm"]
    v = 0.0
    for r in od.values():
        w = r["verdict"]["better"][dim]
        arm = r["a_arm"] if w == "A" else r["b_arm"] if w == "B" else "tie"
        v += 0.5 if arm == "tie" else 1.0 if arm == first else 0.0
    return v / 2


def per_arm(od, arm, f):
    return sum(f(side(r, arm)) for r in od.values()) / 2


def wmean(vals_by_dom, w):
    """Weighted mean of per-domain means; domains without values are left out (weights renormalised)."""
    ds = [d for d in vals_by_dom if vals_by_dom[d]]
    tw = sum(w.get(d, 0) for d in ds)
    return sum(w.get(d, 0) / tw * sum(vals_by_dom[d]) / len(vals_by_dom[d]) for d in ds) if tw else float("nan")


def boot(vals_by_dom, w, n=2000, seed=7):
    rng = random.Random(seed)
    ms = []
    for _ in range(n):
        s = {d: [rng.choice(v) for _ in v] for d, v in vals_by_dom.items() if v}
        ms.append(wmean(s, w))
    ms.sort()
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def fmt(vals_by_dom, w, pct=False, signed=False):
    m = wmean(vals_by_dom, w)
    lo, hi = boot(vals_by_dom, w)
    f = (lambda x: f"{100 * x:+.1f}%" if signed else f"{100 * x:.1f}%") if pct else (lambda x: f"{x:+.3f}" if signed else f"{x:.3f}")
    return f"{f(m)} [{f(lo)}, {f(hi)}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--judge", default=None)
    ap.add_argument("--pool", default="judge/data/pool_strat.jsonl")
    ap.add_argument("--weights", default="judge/data/pool_strat.log.json", help="eligible pairs per domain")
    ap.add_argument("--anchor", default=None, help="path:judge of a j-prompt run on some of the same items")
    a = ap.parse_args()
    run = Path(a.run)
    calls, items = load(run / "results.jsonl", a.judge)
    pool = {}
    for line in open(a.pool, encoding="utf-8"):
        r = json.loads(line)
        pool[r["item"]] = r
    elig = json.load(open(a.weights))["eligible_per_domain"]
    out = [f"# MQM run `{run.name}`\n"]

    # cost and reliability
    st = Counter(r["status"] for r in calls)
    bfile = run / "batches.json"
    cost = sum((v.get("usage") or {}).get("cost") or 0 for v in json.loads(bfile.read_text()).values()) if bfile.exists() else \
        sum((r.get("usage") or {}).get("cost", 0) for r in calls)
    us = [r["usage"] for r in calls if r.get("usage")]
    out.append(f"Calls: {len(calls)} ({dict(st)}); items with both orders: {len(items)}; cost ${cost:.2f}; "
               f"mean prompt {sum(u['prompt'] for u in us) / max(1, len(us)):.0f} tokens, "
               f"output {sum(u['completion'] for u in us) / max(1, len(us)):.0f}.\n")
    cut = sum(1 for od in items.values() for r in od.values() for k in ("translation_a", "translation_b")
              if r["verdict"][k].get("n_errors_cut"))
    if cut:
        out.append(f"Translations with more than {M.MAX_ERRORS} errors (list cut): {cut}.\n")

    # span validity
    found = tot = 0
    for i, od in items.items():
        it = pool.get(i)
        if not it:
            continue
        arm_text = {it["arms"][0]: text(it["x"]), it["arms"][1]: text(it["y"])}
        en = text(it["en"])
        for r in od.values():
            for k, arm in (("translation_a", r["a_arm"]), ("translation_b", r["b_arm"])):
                for e in r["verdict"][k]["errors"]:
                    tot += 1
                    found += e["span"] in (en if e["category"] == "accuracy/omission" else arm_text[arm])
    out.append(f"Spans found verbatim in the translation (omissions: in the English): {found} of {tot} "
               f"({100 * found / max(1, tot):.1f}%).\n")

    for kind, arms in (("real", ("glossary", "plain")), ("null", ("plain", "plain_v1"))):
        ids = sorted(i for i in items if i.startswith(kind + ":"))
        if not ids:
            continue
        doms = sorted({items[i]["xy"]["domain"] for i in ids})
        w = {d: elig.get(d, 0) for d in doms} if kind == "real" else {d: 1 for d in doms}
        if kind == "null":  # one stratum: the null items are a plain random sample
            w = {"all": 1}
        key = (lambda i: items[i]["xy"]["domain"]) if kind == "real" else (lambda i: "all")

        def by_dom(f):
            v = defaultdict(list)
            for i in ids:
                v[key(i)].append(f(items[i]))
            return v

        n_dom = Counter(key(i) for i in ids)
        out.append(f"## {kind} items (n = {len(ids)}; {dict(sorted(n_dom.items()))})\n")
        if kind == "real":
            out.append("Corpus-wide figures weight each domain by its eligible pairs: "
                       + ", ".join(f"{d} {elig.get(d, 0):,}" for d in doms) + ".\n")
        A, B = arms
        out.append(f"| per translation | {A} | {B} | {A} minus {B} |\n|---|---|---|---|")
        rows = [
            ("score (0-100)", lambda t: t["score"]),
            ("errors", lambda t: len(t["errors"])),
            ("MQM penalty (25/5/1)", M.mqm_penalty),
            ("share with a critical error", lambda t: float(any(e["severity"] == "critical" for e in t["errors"]))),
            ("share with a major or critical error", lambda t: float(any(e["severity"] != "minor" for e in t["errors"]))),
        ] + [(f"{c} errors", (lambda c: lambda t: sum(e["category"].split("/")[0] == c for e in t["errors"]))(c)) for c in TOP] \
          + [(f"  {c}", (lambda c: lambda t: sum(e["category"] == c for e in t["errors"]))(c)) for c in M.CATEGORIES if "/" in c]
        for label, f in rows:
            pa = by_dom(lambda od, f=f: per_arm(od, A, f))
            pb = by_dom(lambda od, f=f: per_arm(od, B, f))
            dd = by_dom(lambda od, f=f: per_arm(od, A, f) - per_arm(od, B, f))
            pct = label.startswith("share")
            out.append(f"| {label} | {fmt(pa, w, pct)} | {fmt(pb, w, pct)} | {fmt(dd, w, pct, signed=True)} |")
        out.append(f"\n| preference for {A} (0.5 = none) | score [95% CI] |\n|---|---|")
        for d in M.DIMENSIONS:
            out.append(f"| {d} | {fmt(by_dom(lambda od, d=d: pref(od, d)), w)} |")
        out.append("")
        if kind == "real":
            out.append("By domain (unweighted means):\n")
            out.append("| domain | n | score glossary | score plain | penalty glossary | penalty plain | terminology errors g/p | "
                       "wrong-sense g/p | pref. overall | pref. terminology |\n|---|---|---|---|---|---|---|---|---|---|")
            for d in doms:
                its = [items[i] for i in ids if key(i) == d]
                mn = lambda f: sum(f(od) for od in its) / len(its)  # noqa: E731
                ter = lambda arm: lambda od: per_arm(od, arm, lambda t: sum(e["category"].startswith("terminology") for e in t["errors"]))  # noqa: E731
                ws = lambda arm: lambda od: per_arm(od, arm, lambda t: sum(e["category"] == "terminology/wrong-sense" for e in t["errors"]))  # noqa: E731
                out.append(f"| {d} | {len(its)} | {mn(lambda od: per_arm(od, A, lambda t: t['score'])):.1f} | "
                           f"{mn(lambda od: per_arm(od, B, lambda t: t['score'])):.1f} | "
                           f"{mn(lambda od: per_arm(od, A, M.mqm_penalty)):.1f} | {mn(lambda od: per_arm(od, B, M.mqm_penalty)):.1f} | "
                           f"{mn(ter(A)):.2f} / {mn(ter(B)):.2f} | {mn(ws(A)):.2f} / {mn(ws(B)):.2f} | "
                           f"{mn(lambda od: pref(od, 'overall')):.2f} | {mn(lambda od: pref(od, 'terminology')):.2f} |")
            out.append("")

        # order stability: the same translation annotated as A and as B
        def corr(x, y):
            n = len(x)
            mx, my = sum(x) / n, sum(y) / n
            sx = sum((v - mx) ** 2 for v in x) ** 0.5
            sy = sum((v - my) ** 2 for v in y) ** 0.5
            return sum((u - mx) * (v - my) for u, v in zip(x, y)) / (sx * sy) if sx and sy else float("nan")
        sa, sb, pa_, pb_, na_, nb_ = [], [], [], [], [], []
        for i in ids:
            od = items[i]
            for arm in arms:
                t1, t2 = side(od["xy"], arm), side(od["yx"], arm)
                sa.append(t1["score"]); sb.append(t2["score"])
                pa_.append(M.mqm_penalty(t1)); pb_.append(M.mqm_penalty(t2))
                na_.append(len(t1["errors"])); nb_.append(len(t2["errors"]))
        same_overall = sum(1 for i in ids if pref(items[i], "overall") in (0.0, 1.0)) / len(ids)
        pos = Counter()
        for i in ids:
            for r in items[i].values():
                pos[r["verdict"]["better"]["overall"]] += 1
        as_a = [r["verdict"]["translation_a"]["score"] for i in ids for r in items[i].values()]
        as_b = [r["verdict"]["translation_b"]["score"] for i in ids for r in items[i].values()]
        out.append(f"Order stability ({kind}): the same translation's two annotations correlate r = {corr(sa, sb):.2f} "
                   f"(score), {corr(pa_, pb_):.2f} (penalty), {corr(na_, nb_):.2f} (error count); same overall "
                   f"winner in both orders on {100 * same_overall:.0f}% of items; overall calls A/B/tie "
                   f"{pos['A']}/{pos['B']}/{pos['tie']}; mean score as A {sum(as_a) / len(as_a):.1f}, as B {sum(as_b) / len(as_b):.1f}.\n")

    if a.anchor:
        path, _, aj = a.anchor.rpartition(":")
        _, anc = load(path, aj)
        common = sorted(i for i in items if i in anc and i.startswith("real:"))
        if common:
            def jpref(od):
                first = od["xy"]["a_arm"]
                v = 0.0
                for r in od.values():
                    w_ = r["verdict"]["overall"]
                    arm = r["a_arm"] if w_ == "A" else r["b_arm"] if w_ == "B" else "tie"
                    v += 0.5 if arm == "tie" else 1.0 if arm == first else 0.0
                return v / 2
            res = lambda s: "g" if s > 0.5 else "p" if s < 0.5 else "t"  # noqa: E731
            agree = sum(res(pref(items[i], "overall")) == res(jpref(anc[i])) for i in common)
            ma = sum(pref(items[i], "overall") for i in common) / len(common)
            mb = sum(jpref(anc[i]) for i in common) / len(common)
            out.append(f"Anchor: on {len(common)} items also judged by `{aj}`, the item-level overall outcome agrees on "
                       f"{agree} ({100 * agree / len(common):.0f}%); mean glossary preference m1 {ma:.3f}, {aj} {mb:.3f}.\n")

    txt = "\n".join(out)
    (run / "summary.md").write_text(txt)
    print(txt)


if __name__ == "__main__":
    main()
