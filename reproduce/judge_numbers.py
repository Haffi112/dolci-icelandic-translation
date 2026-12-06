#!/usr/bin/env python3
"""The LLM judges (Section 8, Appendix C, and the error shares in the abstract, introduction and
limitations): reruns judge/analyze.py, judge/compare_runs.py and judge/analyze_mqm.py on the
published judge calls, checks their summaries against the published ones, and computes the
paper's numbers.

    python3 reproduce/judge_numbers.py [--data data] [--out outputs]

No API calls: judge/runs/*/results.jsonl hold every call the judges made (OpenRouter batch API,
5 and 6 Dec 2026). The analysis scripts write into their run folder, so they run on copies in
outputs/judge/. A minute or two (bootstrap intervals).
"""
import json, re, shutil, subprocess, sys
from collections import Counter, defaultdict

from common import REPO, args, jsonl, need, num, write

sys.path.insert(0, str(REPO / "judge"))
import analyze_mqm as AM  # noqa: E402
import prompt_mqm as M  # noqa: E402

JUDGES = ["haiku-low", "haiku-high", "sonnet-low", "opus-low", "fable-low"]


def py(script, *argv, stdout=subprocess.DEVNULL):
    return subprocess.run([sys.executable, str(REPO / script), *map(str, argv)], check=True,
                          stdout=stdout, text=True).stdout


def copy_run(src, dst):
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    return dst


def arm_favoured(r, key="overall"):
    w = r["verdict"][key]
    return r["a_arm"] if w == "A" else r["b_arm"] if w == "B" else "tie"


def judge_pilot(d, o, v):
    """Table 6 and the pilot paragraphs of Appendix C (judge/runs/pilot_j1, prompt j1, blind)."""
    run = copy_run(d / "runs" / "pilot_j1", o / "pilot_j1")
    py("judge/analyze.py", run)
    mine = json.loads((run / "summary.json").read_text())
    v["judge.pilot.summary_identical_to_published"] = mine == json.loads((d / "runs" / "pilot_j1" / "summary.json").read_text())

    by = defaultdict(dict)
    for r in jsonl(run / "results.jsonl"):
        if r["status"] == "ok" and r["kind"] == "real":
            by[(r["judge"], r["item"])][r["order"]] = r
    for j in JUDGES:
        s = mine[j]
        both = [od for (jj, _), od in by.items() if jj == j and len(od) == 2]
        same = sum(arm_favoured(od["xy"]) == arm_favoured(od["yx"]) for od in both)
        v[f"judge.pilot.{j}.pairs"] = s["real"]["n"]
        v[f"judge.pilot.{j}.same_pct"] = num(100 * same / len(both))
        v[f"judge.pilot.{j}.score"] = num(s["real"]["score"])
        v[f"judge.pilot.{j}.ci_low"] = num(s["real"]["ci"][0])
        v[f"judge.pilot.{j}.ci_high"] = num(s["real"]["ci"][1])
        v[f"judge.pilot.{j}.kappa"] = num(mine["consensus"][j]["kappa"])
        v[f"judge.pilot.{j}.usd_per_pair"] = num(2 * s["cost_per_call"])
    v["judge.pilot.haiku-low.second_position_pct"] = num(100 * (1 - mine["haiku-low"]["pos_a"]))
    strong = ["sonnet-low", "opus-low", "fable-low"]
    kap = [mine["agreement"][f"{a}~{b}"]["kappa"] if f"{a}~{b}" in mine["agreement"] else mine["agreement"][f"{b}~{a}"]["kappa"]
           for i, a in enumerate(strong) for b in strong[i + 1:]]
    v["judge.pilot.strong_kappa_min"] = num(min(kap))
    v["judge.pilot.strong_kappa_max"] = num(max(kap))
    v["judge.pilot.mean_prompt_tokens"] = num(mine["opus-low"]["prompt_tok"])

    # the pool behind the pilot: conversations over 6,000 English characters (judge/data/pool.log.json)
    c = json.loads((d / "data" / "pool.log.json").read_text())["counts"]
    v["judge.pool.over_6000_chars_pct"] = num(100 * (1 - c["cand_short"] / c["cand_not_tooluse"]))
    v["judge.pool.real_pairs"] = c["real_items"]


def second_pilot(d, o, v):
    """Opus blind (j1) against Opus with the bank's entries (j3) on the same pairs."""
    txt = py("judge/compare_runs.py", d / "runs" / "pilot_j1" / "results.jsonl:opus-low",
             d / "runs" / "pilot_j3" / "results.jsonl:opus-low-j3", stdout=subprocess.PIPE)
    (o / "compare_j1_j3.md").write_text(txt)
    pub = (d / "runs" / "pilot_j3" / "compare_j1_j3.md").read_text()
    v["judge.j1_j3.compare_identical_to_published"] = txt.strip() == pub.strip()
    real = txt.split("## null items")[0]
    v["judge.j1_j3.pairs"] = int(re.search(r"real items \(n = (\d+)", real)[1])
    nre = r"([+-]?\d\.\d+)"
    for row, key in (("overall score", "overall"), ("terminology score", "terminology")):
        m = re.search(rf"\| {row} \| {nre} \[[^\]]+\] \| {nre} \[[^\]]+\] \| {nre} \[{nre}, {nre}\] \|", real)
        v[f"judge.j1_j3.{key}.blind"] = num(float(m[1]))
        v[f"judge.j1_j3.{key}.with_entries"] = num(float(m[2]))
        v[f"judge.j1_j3.{key}.change_ci_low"] = num(float(m[4]))
        v[f"judge.j1_j3.{key}.change_ci_high"] = num(float(m[5]))


def mqm(d, o, v):
    """Table 3 and the error-annotation paragraphs (judge/runs/mqm_m1, prompt m1, glossary/plain pairs)."""
    run = copy_run(d / "runs" / "mqm_m1", o / "mqm_m1")
    pool, weights = d / "data" / "pool_strat.jsonl", d / "data" / "pool_strat.log.json"
    py("judge/analyze_mqm.py", run, "--pool", pool, "--weights", weights,
       "--anchor", f"{d / 'runs' / 'pilot_j3' / 'results.jsonl'}:opus-low-j3")
    v["judge.mqm.summary_identical_to_published"] = \
        (run / "summary.md").read_text() == (d / "runs" / "mqm_m1" / "summary.md").read_text()

    calls, items = AM.load(run / "results.jsonl")
    elig = json.loads(weights.read_text())["eligible_per_domain"]
    ids = sorted(i for i in items if i.startswith("real:"))
    doms = sorted({items[i]["xy"]["domain"] for i in ids})
    w = {dm: elig[dm] for dm in doms}
    v["judge.mqm.pairs"] = len(ids)
    v["judge.mqm.eligible.Science"] = elig["Science"]

    def by_dom(f):
        out = defaultdict(list)
        for i in ids:
            out[items[i]["xy"]["domain"]].append(f(items[i]))
        return out

    def stat(key, f, pct=False):
        g = by_dom(lambda od: AM.per_arm(od, "glossary", f))
        p = by_dom(lambda od: AM.per_arm(od, "plain", f))
        dd = by_dom(lambda od: AM.per_arm(od, "glossary", f) - AM.per_arm(od, "plain", f))
        k = 100 if pct else 1
        lo, hi = AM.boot(dd, w)
        v[f"judge.mqm.{key}.glossary"] = num(k * AM.wmean(g, w))
        v[f"judge.mqm.{key}.plain"] = num(k * AM.wmean(p, w))
        v[f"judge.mqm.{key}.diff"] = num(k * AM.wmean(dd, w))
        v[f"judge.mqm.{key}.diff_ci_low"], v[f"judge.mqm.{key}.diff_ci_high"] = num(k * lo), num(k * hi)

    cat = lambda c: lambda t: sum(e["category"] == c for e in t["errors"])  # noqa: E731
    stat("score", lambda t: t["score"])
    stat("weighted_errors", M.mqm_penalty)
    stat("major_or_critical", lambda t: float(any(e["severity"] != "minor" for e in t["errors"])), pct=True)
    stat("major_or_critical_not_terminology",
         lambda t: float(any(e["severity"] != "minor" and not e["category"].startswith("terminology") for e in t["errors"])), pct=True)
    stat("any_wrong_sense", lambda t: float(any(e["category"] == "terminology/wrong-sense" for e in t["errors"])), pct=True)
    for c, key in (("terminology/non-standard", "non_standard"), ("terminology/wrong-sense", "wrong_sense"),
                   ("fluency/unnatural", "unnatural"), ("accuracy/untranslated", "untranslated"),
                   ("fluency/grammar", "grammar"), ("fluency/spelling", "spelling")):
        stat(key, cat(c))
    v["judge.mqm.non_standard.fewer_pct"] = num(100 * (1 - AM.wmean(by_dom(lambda od: AM.per_arm(od, "glossary", cat("terminology/non-standard"))), w)
                                                    / AM.wmean(by_dom(lambda od: AM.per_arm(od, "plain", cat("terminology/non-standard"))), w)))

    for dim in ("overall", "terminology", "accuracy", "fluency"):
        pr = by_dom(lambda od, dim=dim: AM.pref(od, dim))
        lo, hi = AM.boot(pr, w)
        v[f"judge.mqm.pref.{dim}"] = num(AM.wmean(pr, w))
        v[f"judge.mqm.pref.{dim}.ci_low"], v[f"judge.mqm.pref.{dim}.ci_high"] = num(lo), num(hi)
    for dm in doms:
        its = [items[i] for i in ids if items[i]["xy"]["domain"] == dm]
        v[f"judge.mqm.pref.overall.{dm}"] = num(sum(AM.pref(od, "overall") for od in its) / len(its))

    # the real pairs' calls: sample, screening, content filter, spans
    sel = json.loads((run / "selection.json").read_text())["items"]
    v["judge.mqm.sampled_pairs"] = sum(1 for x in sel if x.startswith("real:"))
    exc = json.loads((run / "excluded.json").read_text())  # item -> the provider's screening message
    v["judge.mqm.screened_out"] = sum(1 for x in exc if x.startswith("real:"))
    real_calls = [r for r in calls if r["item"].startswith("real:")]
    v["judge.mqm.real_calls"] = len(real_calls)
    v["judge.mqm.real_calls_no_answer"] = sum(r["status"] != "ok" for r in real_calls)
    # spans: every answered call on a real pair, also those whose other order got no answer
    pool_items = {r["item"]: r for r in jsonl(pool)}
    found = tot = 0
    for r in real_calls:
        if r["status"] != "ok":
            continue
        it = pool_items[r["item"]]
        arm_text = {it["arms"][0]: AM.text(it["x"]), it["arms"][1]: AM.text(it["y"])}
        en = AM.text(it["en"])
        for k, arm in (("translation_a", r["a_arm"]), ("translation_b", r["b_arm"])):
            for e in r["verdict"][k]["errors"]:
                tot += 1
                found += e["span"] in (en if e["category"] == "accuracy/omission" else arm_text[arm])
    v["judge.mqm.real_spans"] = tot
    v["judge.mqm.real_spans_verbatim_pct"] = num(100 * found / tot)

    # order stability and position bias, real pairs
    def corr(x, y):
        n = len(x)
        mx, my = sum(x) / n, sum(y) / n
        sx, sy = sum((a - mx) ** 2 for a in x) ** 0.5, sum((b - my) ** 2 for b in y) ** 0.5
        return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy)
    s1, s2, n1, n2 = [], [], [], []
    pos = Counter()
    for i in ids:
        od = items[i]
        for arm in ("glossary", "plain"):
            t1, t2 = AM.side(od["xy"], arm), AM.side(od["yx"], arm)
            s1.append(t1["score"]); s2.append(t2["score"])
            n1.append(len(t1["errors"])); n2.append(len(t2["errors"]))
        for r in od.values():
            pos[r["verdict"]["better"]["overall"]] += 1
    v["judge.mqm.r_score"] = num(corr(s1, s2))
    v["judge.mqm.r_errors"] = num(corr(n1, n2))
    v["judge.mqm.first_position_pct"] = num(100 * pos["A"] / (pos["A"] + pos["B"]))


def main():
    a = args(__doc__)
    d = need(a.data / "judge")
    o = a.out / "judge"
    o.mkdir(parents=True, exist_ok=True)
    v = {}
    judge_pilot(d, o, v)
    second_pilot(d, o, v)
    mqm(d, o, v)
    write(a.out, "judge", v)


if __name__ == "__main__":
    main()
