"""Judge prompt j2 (5 Dec 2026, the user's design): as j1, but the judge also sees the term-bank
entries that the glossary arm was offered for this conversation, is told that they are the standard
for technical terms, and is told that an English term in brackets after the Icelandic one is fine.

The judge is still not told which translation was made with the list. The term list is rebuilt from
the main run's stored lookup (`lookup.results`: the terms shown, each entry's Icelandic word,
synonyms and fields); the stored record has no definitions, and the translator's v4 line ("keep the
term in English, in quotation marks") is left out, so English in quotation marks is judged as before.
"""
import json

import prompt as P1

VERSION = "j2"

SYSTEM = """You review English-to-Icelandic translations. You write Icelandic at a native level and know the established Icelandic terminology of technical and scientific fields.

You will see a conversation between a user and an AI assistant in English, two Icelandic translations of it, Translation A and Translation B, and a term list from Íðorðabankinn, the national Icelandic term bank, for terms that occur in the conversation. Each list entry gives the term bank's Icelandic term (with synonyms) and the fields it comes from; the conversation's likely fields are named at the top. The translations will be used as training data for an Icelandic chat model, so each turn should read as if it had been written in Icelandic.

Compare the two translations on:
1. Accuracy: every turn keeps the meaning of the English; nothing is added or dropped; no prose is left in English. Code, formulas, URLs and literal strings that a task checks stay as they are, while comments in code and the prose around them are translated.
2. Language: grammatical Icelandic (case, gender, number, agreement) that reads naturally, not word-for-word English.
3. Terminology, judged against the term list: where a list entry fits the meaning a technical term has in this conversation, that entry is the standard Icelandic term and is preferred, even if another word is more common in everyday use. Using a list entry in a sense that does not fit (for example an entry from an unrelated field) is an error, a wrong-sense use. Where a listed word is used in its ordinary, non-technical sense, any correct Icelandic word is fine. Terms not on the list are judged by your own knowledge of established usage.
4. Task: constraints in the request, such as length, format, required words or answer labels, still hold in the Icelandic.

An English term in brackets after the Icelandic term, such as "ílag (e. input)", is acceptable and does not count against a translation.

Rate the errors in each translation:
- "major": an error that changes the meaning, leaves a passage untranslated, breaks a constraint of the task, or makes a sentence ungrammatical enough to mislead;
- "minor": awkward wording, a wrong term or a slip that does not change the meaning;
- "none": no errors you would correct.

Count the wrong-sense uses of term-list entries in each translation (0 if none).

Then say which translation is better overall, and which is better in its terminology alone. Answer "tie" when the two are equally good, or when they differ only in ways that do not matter. Do not let length or the order of presentation decide.

Keep the reason to one or two sentences that name the deciding difference."""

SCHEMA = {
    "type": "object",
    "properties": {
        "errors_a": {"type": "string", "enum": ["none", "minor", "major"]},
        "errors_b": {"type": "string", "enum": ["none", "minor", "major"]},
        "wrong_sense_a": {"type": "integer"},
        "wrong_sense_b": {"type": "integer"},
        "terminology": {"type": "string", "enum": ["A", "B", "tie"]},
        "overall": {"type": "string", "enum": ["A", "B", "tie"]},
        "reason": {"type": "string"},
    },
    "required": ["errors_a", "errors_b", "wrong_sense_a", "wrong_sense_b", "terminology", "overall", "reason"],
    "additionalProperties": False,
}

MAX_FIELDS = 4


def _fields(e):
    fs = e.get("fields") or []
    return ", ".join(fs[:MAX_FIELDS]) + (f", +{len(fs) - MAX_FIELDS}" if len(fs) > MAX_FIELDS else "")


def _entry(e):
    syn = (e.get("synonyms") or "").strip()
    return e["is"] + (f" (also {syn})" if syn else "") + (f" [{_fields(e)}]" if e.get("fields") else "")


def term_list(lookup):
    """The term list shown to the judge, from a stored lookup: one line per term, in order of
    first occurrence."""
    if not lookup or not lookup.get("results"):
        return "(no terms found)"
    fields = lookup.get("fields") or []
    lines = [f"Likely fields of the conversation: {', '.join(fields) if fields else 'not determined'}"]
    for t in lookup["results"]:
        es = t.get("entries") or []
        if not es:
            continue
        body = _entry(es[0]) if len(es) == 1 else "  ".join(f"{n + 1}. {_entry(e)}" for n, e in enumerate(es))
        note = "" if t.get("inside", True) or not fields else f"  (no entry from {' or '.join(fields)})"
        lines.append(f"- {t['term']}: {body}{note}")
    return "\n".join(lines)


def user_message(en, a, b, lookup):
    return (f"<english_conversation>\n{P1.render(en)}\n</english_conversation>\n\n"
            f"<term_list>\n{term_list(lookup)}\n</term_list>\n\n"
            f"<translation_a>\n{P1.render(a)}\n</translation_a>\n\n"
            f"<translation_b>\n{P1.render(b)}\n</translation_b>\n\n"
            "Compare Translation A and Translation B and reply with the JSON object only.")


BRACKETS = 'An English term in brackets after the Icelandic term, such as "ílag (e. input)", is acceptable and does not count against a translation.'


def body(model, effort, en, a, b, lookup, max_tokens=8000, system=None):
    return {
        "model": model,
        "messages": [{"role": "system", "content": system or SYSTEM},
                     {"role": "user", "content": user_message(en, a, b, lookup)}],
        "max_tokens": max_tokens,
        "reasoning": {"effort": effort},
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "verdict", "strict": True, "schema": SCHEMA}},
        "usage": {"include": True},
    }


def parse(content):
    v = P1.parse(content)
    if v is None:
        return None
    try:
        v["wrong_sense_a"], v["wrong_sense_b"] = int(v["wrong_sense_a"]), int(v["wrong_sense_b"])
    except (KeyError, TypeError, ValueError):
        return None
    return v


if __name__ == "__main__":
    import sys
    d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "judge/data/lookup_pilot.json"))
    k = next(iter(d))
    print(k)
    print(term_list(d[k]))
