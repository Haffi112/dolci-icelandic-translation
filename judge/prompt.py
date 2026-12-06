"""The judge prompt: an English conversation and two Icelandic translations, A and B.

The judge is not told how either translation was made (no mention of a glossary or a term
bank), so a preference for the bank's terms has to come from the judge's own knowledge.
Both translations are shown with the same English role labels, so a difference in how the
labels were rendered cannot decide anything.
"""
import json

VERSION = "j1"

SYSTEM = """You review English-to-Icelandic translations. You write Icelandic at a native level and know the established Icelandic terminology of technical and scientific fields.

You will see a conversation between a user and an AI assistant in English, and two Icelandic translations of it, Translation A and Translation B. The translations will be used as training data for an Icelandic chat model, so each turn should read as if it had been written in Icelandic.

Compare the two translations on:
1. Accuracy: every turn keeps the meaning of the English; nothing is added or dropped; no prose is left in English. Code, formulas, URLs and literal strings that a task checks stay as they are, while comments in code and the prose around them are translated.
2. Language: grammatical Icelandic (case, gender, number, agreement) that reads naturally, not word-for-word English.
3. Terminology: technical terms use the established Icelandic term where one exists, consistently. A coined term, a calque or an English loan where Icelandic has its own term counts against a translation.
4. Task: constraints in the request, such as length, format, required words or answer labels, still hold in the Icelandic.

Rate the errors in each translation:
- "major": an error that changes the meaning, leaves a passage untranslated, breaks a constraint of the task, or makes a sentence ungrammatical enough to mislead;
- "minor": awkward wording, a wrong term or a slip that does not change the meaning;
- "none": no errors you would correct.

Then say which translation is better overall, and which is better in its terminology alone. Answer "tie" when the two are equally good, or when they differ only in ways that do not matter. Do not let length or the order of presentation decide.

Keep the reason to one or two sentences that name the deciding difference."""

SCHEMA = {
    "type": "object",
    "properties": {
        "errors_a": {"type": "string", "enum": ["none", "minor", "major"]},
        "errors_b": {"type": "string", "enum": ["none", "minor", "major"]},
        "terminology": {"type": "string", "enum": ["A", "B", "tie"]},
        "overall": {"type": "string", "enum": ["A", "B", "tie"]},
        "reason": {"type": "string"},
    },
    "required": ["errors_a", "errors_b", "terminology", "overall", "reason"],
    "additionalProperties": False,
}

LABEL = {"user": "USER", "assistant": "ASSISTANT", "system": "SYSTEM"}


def render(turns):
    return "\n\n".join(f"[{LABEL.get(t['role'], str(t['role']).upper())}]\n{t['content']}" for t in turns)


def user_message(en, a, b):
    return (f"<english_conversation>\n{render(en)}\n</english_conversation>\n\n"
            f"<translation_a>\n{render(a)}\n</translation_a>\n\n"
            f"<translation_b>\n{render(b)}\n</translation_b>\n\n"
            "Compare Translation A and Translation B and reply with the JSON object only.")


def body(model, effort, en, a, b, max_tokens=8000):
    """An OpenRouter chat-completions body. No temperature: the current Claude models reject
    sampling parameters. Thinking is always on for these models; effort sets its depth."""
    return {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": user_message(en, a, b)}],
        "max_tokens": max_tokens,
        "reasoning": {"effort": effort},
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "verdict", "strict": True, "schema": SCHEMA}},
        "usage": {"include": True},
    }


def parse(content):
    """-> dict or None. Tolerates a code fence around the JSON."""
    if not content:
        return None
    s = content.strip()
    if s.startswith("```"):
        s = s.strip("`")
        s = s[s.find("{"):]
    try:
        v = json.loads(s[s.find("{"): s.rfind("}") + 1])
    except (ValueError, TypeError):
        return None
    ok = (v.get("overall") in ("A", "B", "tie") and v.get("terminology") in ("A", "B", "tie")
          and v.get("errors_a") in ("none", "minor", "major") and v.get("errors_b") in ("none", "minor", "major"))
    return v if ok else None
