"""Judge prompt m1 (5 Dec 2026): error-span annotation of both translations, then scores and
per-dimension preferences. The user chose this design over plain 1-5 scores.

The method follows three lines of MT evaluation:
- MQM (Multidimensional Quality Metrics): every error gets a category and a severity, and a
  translation's score is a weighted error count. The categories here are the MQM core
  (accuracy, fluency, terminology, locale) plus three for this data (task constraints, code, other).
- GEMBA-MQM (Kocmi and Federmann 2023): an LLM marks the MQM error spans. Their weights for
  critical, major and minor errors are 25, 5 and 1; analysis applies them, the prompt does not.
- ESA (Error Span Annotation, Kocmi et al. 2024): spans first, then a 0-100 score, so the
  score is anchored in the marked errors. The schema puts each translation's errors before
  its score for that reason.

The term-list rules are those of prompt j3 (the user's rulings of 5 Dec): a fitting entry of
Íðorðabankinn is the standard term; an English term in brackets after the Icelandic term, or
a single English term kept in quotation marks, is not an error. The judge is not told which
translation was made with the list.

Structured outputs: the schema has every property required and additionalProperties false;
Claude's structured outputs support no maxItems or integer bounds, so the cap of 20 errors and
the 0-100 range are stated in the prompt and enforced in parse().
"""
import json

import prompt as P1
import prompt_j2 as P2

VERSION = "m1"

CATEGORIES = [
    "accuracy/mistranslation", "accuracy/omission", "accuracy/addition", "accuracy/untranslated",
    "fluency/grammar", "fluency/spelling", "fluency/unnatural",
    "terminology/non-standard", "terminology/wrong-sense", "terminology/inconsistent",
    "locale", "task", "code", "other",
]
SEVERITIES = ["minor", "major", "critical"]
DIMENSIONS = ["accuracy", "fluency", "terminology", "task", "overall"]
MAX_ERRORS = 20

SYSTEM = """You annotate English-to-Icelandic translations for errors. You write Icelandic at a native level and know the established Icelandic terminology of technical and scientific fields.

You will see a conversation between a user and an AI assistant in English, a term list from Íðorðabankinn, the national Icelandic term bank, for terms that occur in the conversation, and two Icelandic translations of the conversation, Translation A and Translation B. Each list entry gives the term bank's Icelandic term (with synonyms) and the fields it comes from; the conversation's likely fields are named at the top. The translations will be used as training data for an Icelandic chat model, so each turn should read as if it had been written in Icelandic.

Step 1. List the errors in each translation. For each error give:

category, one of:
- "accuracy/mistranslation": the Icelandic says something other than the English;
- "accuracy/omission": something in the English is missing from the Icelandic;
- "accuracy/addition": the Icelandic adds something that is not in the English;
- "accuracy/untranslated": prose left in English. Code, formulas, URLs and literal strings that a task checks stay as they are and are not errors, while comments in code and the prose around them should be translated. An English term in brackets after the Icelandic term, such as "ílag (e. input)", or a single English term kept in quotation marks in place of an Icelandic one, such as „online learning“, is not an error: treat it as equal to a correct Icelandic rendering;
- "fluency/grammar": case, gender, number, agreement, inflection or word order;
- "fluency/spelling": spelling, typos, punctuation or capitalization;
- "fluency/unnatural": correct but not idiomatic Icelandic, such as a calque, word-for-word English, awkward wording or the wrong register;
- "terminology/non-standard": a technical term that is not the established Icelandic term. Where a term-list entry fits the meaning the term has in this conversation, that entry is the standard term, even if another word is more common in everyday use. Terms not on the list are judged by your own knowledge of established usage;
- "terminology/wrong-sense": a term-list entry or another technical term used in a sense that does not fit here, for example an entry from an unrelated field, or a technical term where the English word has its ordinary meaning. Where a listed word is used in its ordinary, non-technical sense, any correct Icelandic word is fine;
- "terminology/inconsistent": the same term rendered in different ways within the conversation;
- "locale": conventions of Icelandic text, such as number and decimal format, dates, units, quotation marks or names;
- "task": a constraint in the request no longer holds in the Icelandic, such as length, format, required words or answer labels;
- "code": code, formulas, markup or literal strings changed when they should have stayed as they were;
- "other": any other error.

severity, one of:
- "critical": the error makes the turn unusable as training data, for example a long passage left untranslated or missing, or an answer changed so that it is no longer correct;
- "major": the error changes the meaning, could confuse or mislead a reader, or breaks a constraint of the task;
- "minor": the error does not change the meaning, but a careful native editor would correct it.

span: the shortest stretch of the translation that contains the error, copied exactly, at most about 12 words. For an omission, quote the English that was left out.

fix: your correction of the span in Icelandic, or an empty string if the span should be deleted.

List the errors in the order they appear. Log each distinct error once, even if it recurs. Log at most 20 errors per translation; if there are more, keep the most severe. Give an empty list for a translation with no errors you would correct.

Step 2. After its errors, score each translation from 0 to 100: 0 means no meaning preserved, 33 some meaning preserved with major errors, 66 most meaning preserved with few errors, and 100 the meaning fully preserved in Icelandic that reads as if written in Icelandic.

Step 3. Say which translation is better in accuracy, fluency, terminology and the task constraints, and which is better overall. Answer "tie" when the two are equally good in that respect, or differ only in ways that do not matter; for the task, answer "tie" when the request has no constraints that the two treat differently. Do not let length or the order of presentation decide.

Keep the reason to one or two sentences that name the deciding difference."""

_ERROR = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": CATEGORIES},
        "severity": {"type": "string", "enum": SEVERITIES},
        "span": {"type": "string"},
        "fix": {"type": "string"},
    },
    "required": ["category", "severity", "span", "fix"],
    "additionalProperties": False,
}
_TRANSLATION = {
    "type": "object",
    "properties": {"errors": {"type": "array", "items": _ERROR}, "score": {"type": "integer"}},
    "required": ["errors", "score"],
    "additionalProperties": False,
}
_PREF = {"type": "string", "enum": ["A", "B", "tie"]}
SCHEMA = {
    "type": "object",
    "properties": {
        "translation_a": _TRANSLATION,
        "translation_b": _TRANSLATION,
        "better": {"type": "object", "properties": {d: _PREF for d in DIMENSIONS},
                   "required": DIMENSIONS, "additionalProperties": False},
        "reason": {"type": "string"},
    },
    "required": ["translation_a", "translation_b", "better", "reason"],
    "additionalProperties": False,
}


def user_message(en, a, b, lookup):
    return (f"<english_conversation>\n{P1.render(en)}\n</english_conversation>\n\n"
            f"<term_list>\n{P2.term_list(lookup)}\n</term_list>\n\n"
            f"<translation_a>\n{P1.render(a)}\n</translation_a>\n\n"
            f"<translation_b>\n{P1.render(b)}\n</translation_b>\n\n"
            "Annotate Translation A and Translation B and reply with the JSON object only.")


def body(model, effort, en, a, b, lookup, max_tokens=4000):
    """OpenRouter chat-completions body. `provider.require_parameters` routes only to providers
    that support every parameter sent, so the schema is enforced; run_pilot strips it for batch
    requests, which OpenRouter sends to Anthropic.

    max_tokens: OpenRouter holds a batch request's worst case (max_tokens) from the account until the
    batch ends. Outputs at effort low were 560 to 860 tokens and the 20-error cap bounds them near
    2,000, so 4,000 (the first 1,008 requests of runs/mqm_m1 went out with 12,000)."""
    return {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": user_message(en, a, b, lookup)}],
        "max_tokens": max_tokens,
        "reasoning": {"effort": effort},
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "annotation", "strict": True, "schema": SCHEMA}},
        "provider": {"require_parameters": True},
        "usage": {"include": True},
    }


def parse(content):
    """-> dict or None. Checks the structure, clamps scores to 0-100, keeps at most MAX_ERRORS
    errors per translation (flagging the cut), and adds the old top-level keys `overall` and
    `terminology` so the j-prompt analysis code can read the preferences."""
    if not content:
        return None
    s = content.strip()
    try:
        v = json.loads(s[s.find("{"): s.rfind("}") + 1])
    except (ValueError, TypeError):
        return None
    try:
        for k in ("translation_a", "translation_b"):
            t = v[k]
            t["score"] = max(0, min(100, int(t["score"])))
            errs = [e for e in t["errors"] if e.get("category") in CATEGORIES and e.get("severity") in SEVERITIES
                    and isinstance(e.get("span"), str) and isinstance(e.get("fix"), str)]
            if len(errs) != len(t["errors"]):
                return None
            if len(errs) > MAX_ERRORS:
                t["n_errors_cut"] = len(errs) - MAX_ERRORS
                errs = sorted(errs, key=lambda e: -SEVERITIES.index(e["severity"]))[:MAX_ERRORS]
            t["errors"] = errs
        if any(v["better"].get(d) not in ("A", "B", "tie") for d in DIMENSIONS):
            return None
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    v["overall"], v["terminology"] = v["better"]["overall"], v["better"]["terminology"]
    return v


WEIGHTS = {"minor": 1, "major": 5, "critical": 25}  # GEMBA-MQM


def mqm_penalty(t):
    """Weighted error count of one translation (higher = worse)."""
    return sum(WEIGHTS[e["severity"]] for e in t["errors"])
