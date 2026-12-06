"""Per-translation record of the terminology: what was looked up, what the
termbank offered, and what the translation did with each term.

translate.py adds the result to every "ok" lookup-arm record as
`terminology`, one entry per looked-up term:

    {"term": "confounding factor",
     "matched": "confounding factor",          # the index key that hit, or null
     "offered": [{"is": "gruggandi þáttur", "synonyms": "blandþáttur, truflandi þáttur",
                  "collections": ["Faraldsfræði"], "fields": ["medicine"]}],
     "partial": [],                            # entries for parts, when the whole term had none
     "used": "gruggandi þáttur",               # the offered word found in the translation, or null
     "bracketed": false,                       # the term got "(e. ...)" in some turn
     "outcome": "bank"}                        # bank | bank+bracket | english | bracket | own | none

A term counts as bracketed when a gloss, normalised and singularised the way
the lookup does it ("P-bodies" -> "p body"), equals the term or its index key.

`outcome`: "bank" when an offered word (or one of its synonyms) is in the
translation; "english" when the English term stands in quotation marks
(prompt v4, for a term whose entries do not fit); "bracket" when the term was
bracketed; "own" when
the bank offered something and the translation used neither it nor a bracket;
"none" when the bank had nothing and there is no bracket.

Matching is on stems, because Icelandic inflects: each word of an offered term
must appear as a word starting with its first max(4, len - 2) letters, after
folding á/æ/ö to a on both sides (þáttur, þætti). Other stem changes (fjörður,
firði) are still missed, so "own" can be a missed "bank".

    python3 harness/terminology.py pilot/runs/muse__lookup.jsonl   # backfill a run file
"""
import json, re, sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1] / "termbank"))
from lookup import norm, variants  # noqa: E402

WORD = re.compile(r"[a-záðéíóúýþæö]+")
# fold the vowel changes inflection makes most often, so þáttur matches þætti
# and mörk matches markanna; applied to both sides before comparing stems
FOLD = str.maketrans({"á": "a", "æ": "a", "ö": "a"})


def stems(term):
    return [w[:max(4, len(w) - 2)] for w in WORD.findall(term.lower().translate(FOLD))]


def present(term, words):
    """words: the translation's lower-cased words (unfolded; folded here)."""
    st = stems(term)
    folded = {w.translate(FOLD) for w in words}
    return bool(st) and all(any(w.startswith(s) for w in folded) for s in st)


def candidates(entry):
    """An offered entry's headword first, then its synonyms."""
    return [entry["is"]] + [s.strip() for s in (entry.get("synonyms") or "").split(",") if s.strip()]


def document(results, messages_is, glosses):
    """results: lookup.summary() output. -> list of per-term dicts (see module doc)."""
    text = " ".join(t["content"] for t in messages_is)
    words = set(WORD.findall(text.lower()))
    bracketed = {norm(g) for turn in (glosses or []) for g in turn}
    bracketed |= {v for g in list(bracketed) for v in variants(g)}
    out = []
    for r in results:
        offered = r.get("entries") or [{"is": w} for w in r.get("is", [])]
        partial = r.get("partial") or []
        used = next((c for e in offered for c in candidates(e) if present(c, words)), None)
        if used is None:
            used = next((w for p in partial for w in p.get("is", []) if present(w, words)), None)
        br = norm(r["term"]) in bracketed or (r.get("matched") or "") in bracketed
        en = bool(re.search(r"[„“\"']\s*" + re.escape(r["term"]) + r"\w{0,3}\s*[“”\"']", text, re.I))
        has_entry = bool(offered or partial)
        if used and used.startswith("„"):     # a reviewer's keep-in-English entry
            used, en = None, True
        outcome = ("bank+bracket" if used and br else "bank" if used else "english" if en else
                   "bracket" if br else "own" if has_entry else "none")
        out.append({"term": r["term"], "matched": r.get("matched"), "offered": offered,
                    "partial": partial, "used": used, "bracketed": br, "outcome": outcome})
    return out


def backfill(path):
    """Records written before 28 Oct evening stored offered words without their
    collections. The lookup is deterministic, so rebuild them from the recorded
    terms and fields, then add `terminology`."""
    from lookup import TermBank, summary
    tb = TermBank.load()
    rows = [json.loads(l) for l in Path(path).open(encoding="utf-8")]
    n = 0
    for r in rows:
        if r.get("status") == "ok" and r.get("lookup"):
            lk = r["lookup"]
            lk["results"] = summary(tb.lookup_many(lk["terms"]), lk.get("fields"))
            r["terminology"] = document(lk["results"], r["messages_is"], r.get("glosses"))
            n += 1
    with Path(path).open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{path}: terminology added to {n} records")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        backfill(p)
