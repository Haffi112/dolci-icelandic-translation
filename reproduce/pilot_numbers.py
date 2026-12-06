#!/usr/bin/env python3
"""The model pilot (Section 4.5): reruns pilot/analyze.py and pilot/analyze_ratings.py on the
published pilot translations and ratings, checks that their outputs equal the published ones,
and extracts the paper's numbers.

    python3 reproduce/pilot_numbers.py [--data data] [--out outputs]

No API calls: the translations in pilot/runs*/ are the ones the pilot made (OpenRouter, 28 Oct 2026).
"""
import json, subprocess, sys

from common import REPO, args, jsonl, need, num, write


def run(script, *argv):
    subprocess.run([sys.executable, str(REPO / script), *map(str, argv)], check=True, stdout=subprocess.DEVNULL)


def main():
    a = args(__doc__)
    p = need(a.data / "pilot")
    o = a.out / "pilot"
    o.mkdir(parents=True, exist_ok=True)
    run("pilot/analyze.py", "--runs", p / "runs", "--prompts", p / "data" / "prompts.jsonl", "--out", o / "auto_metrics.json")
    run("pilot/analyze_ratings.py", "--ratings", p / "results" / "ratings", "--key", p / "rating" / "key.json",
        "--prompts", p / "data" / "prompts.jsonl", "--out", o / "rating_tally.json")

    v = {}
    for name in ("auto_metrics.json", "rating_tally.json"):
        mine, pub = json.loads((o / name).read_text()), json.loads((p / "results" / name).read_text())
        v[f"pilot.{name}.identical_to_published"] = mine == pub

    m = json.loads((o / "auto_metrics.json").read_text())
    v["pilot.prompts"] = m["n_prompts"]
    v["pilot.candidates"] = sum(1 for _ in jsonl(p / "data" / "shortlist.jsonl"))  # the term-dense shortlist read by hand
    v["pilot.translations_ok"] = sum(s["status"].get("ok", 0) for s in m["systems"].values())
    for model in ("kimi", "muse"):
        ad = m["adoption"][model]
        v[f"pilot.{model}.hit_terms"] = ad["hit_terms"]
        v[f"pilot.{model}.adopted_lookup_pct"] = num(100 * ad["adopted_lookup"])
        v[f"pilot.{model}.adopted_nolookup_pct"] = num(100 * ad["adopted_nolookup"])
    v["pilot.muse_cost_share_of_kimi"] = num(m["systems"]["muse__lookup"]["cost_per_example"]
                                               / m["systems"]["kimi__lookup"]["cost_per_example"])

    t = json.loads((o / "rating_tally.json").read_text())
    (rater,) = t["raters"].values()  # one native-speaker rater
    v["pilot.rated_items"] = len(rater["items"])
    for s, st in rater["systems"].items():
        v[f"pilot.rating.{s}.overall"] = num(st["overall"])
        v[f"pilot.rating.{s}.terms"] = num(st["terms"])

    # the early-check threshold's reference: mean output tokens of the prompt-v4 pilot (25 prompts, Muse)
    rows = {r["id"]: r for r in jsonl(p / "runs_v4" / "muse__auto.jsonl")}
    v["pilot.v4_mean_output_tokens"] = num(sum(sum(c["completion"] for c in r["calls"]) for r in rows.values()) / len(rows))
    write(a.out, "pilot", v)


if __name__ == "__main__":
    main()
