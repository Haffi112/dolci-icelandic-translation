"""Offline Íðorðabankinn lookup: the function behind the harness's lookup_terms tool.

    tb = TermBank.load()
    res = tb.lookup_many(["racemic mixture", "eigenvalues"])
    print(format_results(res))       # what the model sees as the tool result

A term is matched in three steps, stopping at the first that finds something:
  1. the normalised term itself;
  2. spelling variants: English plural to singular on the last word (the head
     of an English compound), the Latin and Greek plurals science uses
     (matrices, nuclei, spectra), British to American spelling, and an open
     compound closed up ("data base" -> "database");
  3. for a multi-word term, its longest parts that do match, flagged as
     partial so the model knows the whole term is not in the bank.

Results are grouped by Icelandic word, so "fall" listed by both Stærðfræði and
Tölvuorðasafnið shows once with both collections, and groups confirmed by more
collections come first.
"""
import gzip, json, re
from pathlib import Path

from subjects import subject

HERE = Path(__file__).resolve().parent
INDEX = HERE / "idord_en_is.json.gz"

MAX_GROUPS = 5          # Icelandic alternatives shown per term
MAX_DEFS = 3            # of those, how many carry a definition
DEF_SHOWN = 140         # characters of definition shown to the model


def norm(s):
    s = (s or "").lower().replace("’", "'")
    s = re.sub(r"[\-‐‑–—_/]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" .,;:!?()[]{}\"'„“”`*")
    return re.sub(r"^(the|a|an) ", "", s)


IRREGULAR = {
    "matrices": ["matrix"], "indices": ["index"], "vertices": ["vertex"],
    "apices": ["apex"], "appendices": ["appendix"], "analyses": ["analysis"],
    "hypotheses": ["hypothesis"], "theses": ["thesis"], "syntheses": ["synthesis"],
    "bases": ["basis", "base"], "axes": ["axis", "axe"], "crises": ["crisis"],
    "phenomena": ["phenomenon"], "criteria": ["criterion"], "mitochondria": ["mitochondrion"],
    "ganglia": ["ganglion"], "nuclei": ["nucleus"], "radii": ["radius"], "foci": ["focus"],
    "stimuli": ["stimulus"], "fungi": ["fungus"], "bacilli": ["bacillus"], "loci": ["locus"],
    "bacteria": ["bacterium"], "spectra": ["spectrum"], "quanta": ["quantum"],
    "maxima": ["maximum"], "minima": ["minimum"], "optima": ["optimum"], "media": ["medium"],
    "strata": ["stratum"], "ova": ["ovum"], "formulae": ["formula"], "larvae": ["larva"],
    "algae": ["alga"], "vertebrae": ["vertebra"], "antennae": ["antenna"],
    "genera": ["genus"], "corpora": ["corpus"], "lumina": ["lumen"], "foramina": ["foramen"],
    "feet": ["foot"], "teeth": ["tooth"], "children": ["child"], "mice": ["mouse"],
    "lice": ["louse"], "geese": ["goose"], "men": ["man"], "women": ["woman"],
}

SPELLING = [(r"isation", "ization"), (r"ise\b", "ize"), (r"ised\b", "ized"),
            (r"ising\b", "izing"), (r"yse\b", "yze"), (r"our\b", "or"),
            (r"tre\b", "ter"), (r"ae", "e"), (r"oe", "e"), (r"ll(ing|ed)\b", r"l\1")]

STOP = {"of", "and", "or", "in", "on", "for", "to", "with", "by", "at", "from",
        "the", "a", "an", "its", "their", "as", "per", "into", "between"}


def singulars(word):
    out = list(IRREGULAR.get(word, []))
    if len(word) > 3 and word.endswith("ies"):
        out.append(word[:-3] + "y")
    if len(word) > 3 and word.endswith("ves"):
        out += [word[:-3] + "f", word[:-3] + "fe"]
    if re.search(r"(s|x|z|ch|sh)es$", word):
        out.append(word[:-2])
    if word.endswith("s") and not re.search(r"(ss|us|is)$", word) and len(word) > 3:
        out.append(word[:-1])
    return out


def variants(key):
    """Candidate index keys for a normalised term, best first, no duplicates."""
    toks = key.split(" ")
    cands = [key]
    for sg in singulars(toks[-1]):
        cands.append(" ".join(toks[:-1] + [sg]))
    for c in list(cands):
        for pat, rep in SPELLING:
            v = re.sub(pat, rep, c)
            if v != c:
                cands.append(v)
    if len(toks) == 2:
        cands.append("".join(toks))
    seen, out = set(), []
    for c in cands:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


class TermBank:
    def __init__(self, data):
        self.entries = data["entries"]
        self.index = data["index"]
        self.collections = data["collections"]

    @classmethod
    def load(cls, path=INDEX):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return cls(json.load(f))

    def find(self, key):
        """-> (matched_key, [entry ids]) for the first variant that hits."""
        for v in variants(key):
            ids = self.index.get(v)
            if ids:
                return v, ids
        return None, []

    def groups(self, key, ids):
        by_is = {}
        for i in ids:
            en, is_, syn, coll, definition = self.entries[i]
            g = by_is.setdefault(is_.lower(), {
                "is": is_, "synonyms": syn, "collections": [], "definition": "",
                "headword": False})
            name = self.collections.get(coll, coll)
            if (coll, name) not in [(c, n) for c, n, _ in g["collections"]]:
                g["collections"].append((coll, name, subject(coll)))
            if definition and not g["definition"]:
                g["definition"] = f"({name}) {definition}"
            if not g["synonyms"] and syn:
                g["synonyms"] = syn
            g["headword"] |= norm(en) == key
        # headword matches before synonym matches, then by how many collections agree
        return sorted(by_is.values(), key=lambda g: (-g["headword"], -len(g["collections"])))

    def lookup(self, term):
        key = norm(term)
        res = {"term": term, "key": key, "matched": None, "groups": [], "partial": []}
        if not key:
            return res
        matched, ids = self.find(key)
        if ids:
            res["matched"] = matched
            res["groups"] = self.groups(matched, ids)
            return res
        toks = key.split(" ")
        if len(toks) < 2:
            return res
        # longest matching parts, left to right, never overlapping
        i = 0
        while i < len(toks):
            for j in range(len(toks), i, -1):
                span = " ".join(toks[i:j])
                if j - i == 1 and (span in STOP or len(span) < 4):
                    continue
                if j - i == len(toks):
                    continue
                m, ids = self.find(span)
                if ids:
                    res["partial"].append({"part": span, "matched": m,
                                           "groups": self.groups(m, ids)})
                    i = j - 1
                    break
            i += 1
        return res

    def lookup_many(self, terms):
        seen, out = set(), []
        for t in terms:
            k = norm(t)
            if k and k not in seen:
                seen.add(k)
                out.append(self.lookup(t))
        return out


def _fmt_groups(groups, indent, max_groups=MAX_GROUPS, max_defs=MAX_DEFS):
    lines = []
    for n, g in enumerate(groups[:max_groups]):
        colls = "; ".join(f"{name} = {subj}" for _, name, subj in g["collections"][:3])
        if len(g["collections"]) > 3:
            colls += f"; +{len(g['collections']) - 3}"
        line = f"{indent}{n + 1}. {g['is']}"
        if g["synonyms"]:
            line += f" (also: {g['synonyms']})"
        line += f"  [{colls}]"
        if n < max_defs and g["definition"]:
            d = g["definition"]
            if len(d) > DEF_SHOWN:
                d = d[:DEF_SHOWN].rsplit(" ", 1)[0] + " …"
            line += f": {d}"
        lines.append(line)
    if len(groups) > max_groups:
        lines.append(f"{indent}(+{len(groups) - max_groups} more entries)")
    return lines


def _by_field(groups, fields):
    """Entries from the conversation's fields first. -> (groups, any from those fields)."""
    if not fields:
        return groups, True
    # within a group too, so a matching collection is not hidden behind "+3"
    groups = [dict(g, collections=sorted(g["collections"], key=lambda c: c[2] not in fields))
              for g in groups]
    inside = [g for g in groups if any(subj in fields for _, _, subj in g["collections"])]
    return inside + [g for g in groups if g not in inside], bool(inside)


def format_results(results, fields=None):
    """The tool result as the model reads it: compact text, one block per term.

    With `fields` (prompt v2), entries from those fields are listed first, and a
    term whose entries all come from other fields gets a line saying so, because
    then the headword may be another field's coinage (rated item i006)."""
    fields = [f for f in (fields or []) if f]
    note = f"(no entry from {' or '.join(fields)}; check the synonyms)"
    lines = []
    for r in results:
        if r["groups"]:
            groups, inside = _by_field(r["groups"], fields)
            lines.append(f"{r['term']}:")
            lines += _fmt_groups(groups, "  ")
            if not inside:
                lines.append("  " + note)
        elif r["partial"]:
            lines.append(f"{r['term']}: no entry for the whole term. Entries for its parts:")
            for p in r["partial"]:
                groups, inside = _by_field(p["groups"], fields)
                lines.append(f"  {p['part']}:")
                lines += _fmt_groups(groups, "    ", max_groups=3, max_defs=1)
                if not inside:
                    lines.append("    " + note)
        else:
            lines.append(f"{r['term']}: no entry")
    return "\n".join(lines)


def summary(results, fields=None):
    """Log form, stored with every translation: which terms hit, and each Icelandic
    entry offered with its collections and fields, in the order the model saw them."""
    def entries(groups, k):
        return [{"is": g["is"], "synonyms": g["synonyms"],
                 "collections": [name for _, name, _ in g["collections"]],
                 "fields": sorted({subj for _, _, subj in g["collections"]})} for g in groups[:k]]
    out = []
    for r in results:
        groups, _ = _by_field(r["groups"], fields)
        out.append({"term": r["term"], "matched": r["matched"],
                    "is": [g["is"] for g in groups[:MAX_GROUPS]],
                    "entries": entries(groups, MAX_GROUPS),
                    "partial": [{"part": p["part"], "is": [g["is"] for g in _by_field(p["groups"], fields)[0][:3]],
                                 "entries": entries(_by_field(p["groups"], fields)[0], 3)}
                                for p in r["partial"]]})
    return out


if __name__ == "__main__":
    import sys
    tb = TermBank.load()
    print(format_results(tb.lookup_many(sys.argv[1:] or [
        "racemic mixture", "eigenvalues", "function", "systematic absences",
        "normality", "standard deviation", "photosynthesis", "matrices", "hash table"])))
