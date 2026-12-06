"""Unblind the ratings and tally them per system.

    python3 pilot/analyze_ratings.py

Reads the rating documents exported from the page's store (one JSON per item,
under pilot/results/ratings/raters/<rater id>/items/) and pilot/rating/key.json,
which maps each card id to the systems that produced that text. Only items
where every card has both scores count. A card shared by several systems
gives its score to each of them.

Prints per system: items, mean overall, mean terms; then the head-to-heads
that answer the pilot's two questions (does the lookup help each model, and
which model is better in each arm) as wins / ties / losses per item.
"""
import argparse, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYSTEMS = ["kimi__lookup", "kimi__nolookup", "muse__lookup", "muse__nolookup"]
PAIRS = [("kimi__lookup", "kimi__nolookup"), ("muse__lookup", "muse__nolookup"),
         ("kimi__lookup", "muse__lookup"), ("kimi__nolookup", "muse__nolookup")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratings", type=Path, default=HERE / "results" / "ratings")
    ap.add_argument("--key", type=Path, default=HERE / "rating" / "key.json")
    ap.add_argument("--prompts", type=Path, default=HERE / "data" / "prompts.jsonl")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "rating_tally.json")
    args = ap.parse_args()

    key = json.loads(args.key.read_text())
    subj = {json.loads(l)["id"]: json.loads(l)["subject"] for l in args.prompts.open(encoding="utf-8")}
    report = {"build": key["build"], "raters": {}}

    for rater_dir in sorted((args.ratings / "raters").glob("*/items")):
        rater = rater_dir.parent.name
        per_item = {}                   # item -> system -> (overall, terms)
        notes = {}
        for f in sorted(rater_dir.glob("*.json")):
            doc = json.loads(f.read_text())
            item = f.stem
            k = key["items"].get(item)
            if not k or not k["cards"]:
                continue
            s = doc.get("s") or {}
            if not all(c in s and s[c].get("o") and s[c].get("t") for c in k["cards"]):
                continue                # not finished
            per_item[item] = {sys_: (s[c]["o"], s[c]["t"]) for c, systems in k["cards"].items() for sys_ in systems}
            if doc.get("note"):
                notes[item] = doc["note"]

        print(f"rater {rater}: {len(per_item)} finished items (build {key['build']})\n")
        print(f"{'system':16}{'n':>4}{'overall':>9}{'terms':>7}")
        sys_stats = {}
        for sname in SYSTEMS:
            sc = [v[sname] for v in per_item.values() if sname in v]
            if sc:
                o = sum(x[0] for x in sc) / len(sc)
                t = sum(x[1] for x in sc) / len(sc)
                sys_stats[sname] = {"n": len(sc), "overall": o, "terms": t}
                print(f"{sname:16}{len(sc):>4}{o:>9.2f}{t:>7.2f}")

        print(f"\n{'head-to-head (per item)':34}{'overall W/T/L':>15}{'terms W/T/L':>14}")
        h2h = {}
        for a, b in PAIRS:
            res = {"overall": [0, 0, 0], "terms": [0, 0, 0]}
            for v in per_item.values():
                if a in v and b in v:
                    for j, dim in enumerate(("overall", "terms")):
                        d = v[a][j] - v[b][j]
                        res[dim][0 if d > 0 else 1 if d == 0 else 2] += 1
            h2h[f"{a} vs {b}"] = res
            fmt = lambda r: "/".join(map(str, r))
            print(f"{a + ' vs ' + b:34}{fmt(res['overall']):>15}{fmt(res['terms']):>14}")

        print("\nper item (overall/terms)")
        print(f"{'item':6}{'subject':30}" + "".join(f"{s:>16}" for s in SYSTEMS))
        for item, v in sorted(per_item.items()):
            sj = subj.get(key["items"][item]["dolci_id"], "")
            print(f"{item:6}{sj[:28]:30}" + "".join(f"{('%d/%d' % v[s]) if s in v else '-':>16}" for s in SYSTEMS))
        for item, n in notes.items():
            print(f"  note {item}: {n}")
        report["raters"][rater] = {"items": per_item, "systems": sys_stats, "head_to_head": h2h, "notes": notes}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
