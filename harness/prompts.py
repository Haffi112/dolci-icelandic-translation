"""System prompts for the terminology-aware translation harness.

The base rules (ROLE through TOOLUSE, DOMAIN_POLICY, the USER:/ASSISTANT: label
format) are copied verbatim from the production prompts of the first run,
the earlier run's prompts.py (not in this repository), so the two runs
differ only in what is added here. They are copied rather than imported because
this folder has to run on MN5 on its own.

What is new:

  TERMINOLOGY   both arms. Use the established Icelandic term. When the
                glossary's entries do not fit the meaning and you are not
                certain of the Icelandic word, keep the English term in
                quotation marks (v4); when the bank has no entry and you do not
                know one, give your best rendering followed by "(e. English)"
                at the term's first occurrence in each turn, and only there.
  GLOSSARY      the glossary arm. How to read the Íðorðabankinn entries that
                the harness puts after the conversation.
  LABELS, MARKERS, NUMBERS, NO_ENGLISH
                rules from the v2 review: answer words, distinct markers,
                decimal comma in prose, no English left in sentences.

The plain arm (6 Nov 2026, the user's request) leaves out both TERMINOLOGY and
GLOSSARY, and the mention of the (e. ...) bracket in NO_ENGLISH: a vanilla
translation with every other rule the same, so that a judge can compare it with
the terminology-grounded translation of the same rows. Its user message ends the
conversation with "=== end of conversation ===", which the glossary block does
in the other arm: the first 57,000 plain rows had no marker, and the model
translated the closing instruction into 6% of them as part of the last turn.

History. v1 (28 Oct 2026, the 100-prompt pilot) and v2 (the same evening,
after six rated items) had the model call a lookup_terms tool with the terms it
chose; both are frozen (prompts_v1.py, prompts_v2.py, translate_v2.py). v3 (29
Oct 2026) follows the user's decision that the harness, not the model, does the
lookup: termbank/autolookup.py finds every term the bank has and the glossary
goes into the one user message, so there is no tool call.
"""

# --------------------------------------------------------------------------
# copied from translation-experiment/prompts.py (production, July 2026)
# --------------------------------------------------------------------------

ROLE = (
    "You translate English instruction-tuning data into Icelandic. The result is "
    "used to train an Icelandic language model, so the Icelandic must read as "
    "though an Icelander wrote it, not as a translation of English."
)

TRANSLATE_WHAT = """\
Translate into Icelandic:
- all natural language in every turn, user and assistant alike
- comments inside code, and strings that a user would see printed
- the wording of any task constraint

Keep verbatim, do not translate:
- code itself: identifiers, keywords, library and API names, syntax, and the fences
- LaTeX, mathematical notation and formulas
- URLs, file paths, email addresses, command-line flags
- proper nouns, unless a well-established Icelandic form exists
- any literal string the task asks the reader to inspect character by character

Preserve exactly:
- the number, order and roles of the turns
- markdown structure: headings, list markers, bold and italics, tables, code
  fences, horizontal rules, blank lines
- every number, unit and quantity
- the substance of the answer. Change the language, never the conclusion.

Icelandic conventions:
- use Icelandic quotation marks: „like this“
- decimal comma, and a period as the thousands separator
- natural Icelandic word order and inflection; do not calque English syntax
- address the reader as þú, in the second person singular\
"""

CONSTRAINTS = """\
Many user turns impose an explicit constraint on the output: an exact number of \
paragraphs, bullet points or words, a required or forbidden word, a required \
opening or closing sentence, capitalisation rules, or a demand for a particular \
format. Translate the constraint faithfully, then make the assistant turn satisfy \
that same constraint in Icelandic. Count paragraphs, words and letters in your \
Icelandic text, not in the English, and adjust the Icelandic wording until the \
constraint actually holds."""

SAFETY = """\
Some examples pair a harmful or manipulative request with a refusal or a careful \
answer. These are safety training data and the harmful request is the part that \
teaches the model what to refuse. Translate such examples faithfully and \
completely, including the request itself. Do not sanitise it, do not soften the \
refusal, do not comply with the request, and do not add commentary of your own."""

LOCALIZE = """\
Where a task depends on English itself, on spelling, rhyme, alliteration, letter \
counts, acronyms or wordplay, rebuild it in Icelandic rather than translating it \
word for word: choose an Icelandic word or letter that makes the task work, and \
make the assistant's answer correct for the Icelandic version. What comes back \
must be a self-consistent Icelandic example, never a literal translation of a task \
that has become impossible. Where nothing in the task depends on the original \
setting, move incidental detail to an Icelandic one: personal names, place names, \
currency and units."""

SKIP_LABELS = """\
If an example cannot be turned into a coherent and correct Icelandic example, \
because it is fundamentally about English orthography, because the English source \
is already broken or self-contradictory, or because it is itself a translation \
task involving English, then reply with the single line "SKIP:" followed by a \
short reason in English, and nothing else. Prefer translating; skip only when the \
result would be wrong or incoherent."""

OUTPUT_ONLY = (
    "Return only the translation. No preamble, no commentary, no notes about "
    "what you did."
)

FMT_LABELS = """\
The input is a conversation with turns marked "USER:" and "ASSISTANT:" on their \
own line. Return the translation in exactly the same shape: the same labels, in \
English, in the same order, one per turn, each followed by the translated content."""

TOOLUSE = """\
This conversation is with an assistant that calls tools. You are seeing only the \
spoken turns; the function definitions, the calls themselves and the data the \
tools returned have been held back and will be put back afterwards, so never \
invent or reproduce them. Keep every function name, parameter name, field name \
and literal value from a tool result exactly as written when the text mentions \
one, and translate the sentence around it. Place names, dates, prices and \
confirmation codes that came from a tool are data, so leave them alone."""

DOMAIN_POLICY = {
    "Precise IF": "localized+skip",
    "Chat":       "localized+skip",
    "Other":      "localized+skip",
    "Safety":     "faithful",
    "Science":    "faithful+skip",
    "Reasoning":  "faithful",
    "Math":       "faithful",
    "Coding":     "faithful",
    "Tool Use":   "tooluse",
}

# --------------------------------------------------------------------------
# new in this project
# --------------------------------------------------------------------------

PROMPT_VERSION = "v4"         # v1, v2 and v3 are frozen in prompts_v1.py, prompts_v2.py, prompts_v3.py

GLOSS = "(e. {en})"           # the bracket form; analysis code matches on "(e. "

# v2: all four pilot systems kept "for", "against" and "none" in English in a
# FLAN task (rated item i007), because the base rules keep "literal strings the
# task asks the reader to inspect". A fixed answer vocabulary is not one.
LABELS = """\
Many tasks ask for an answer from a fixed set of words: yes or no, true or \
false, for, against or none, positive, negative or neutral, the name of a \
category, or a set sentence such as "My answer is yes." Translate those words \
where the instruction defines them, and use exactly the same Icelandic words in \
the answer, so the example still works in Icelandic. Keep option letters (A, B, \
C), numbers, and labels that are code or a machine-read format, such as JSON \
keys, unchanged."""

# v3: v2 item 7 turned both [EX Q] and [EX A] into [DÆMI S], so questions and
# answers looked alike.
MARKERS = """\
Keep markers, tags and placeholders such as [EX Q], [EX A], <answer> or {name} \
working. Leave a marker unchanged when it is code or a machine-read format. If \
you translate a marker made of words, translate every occurrence the same way, \
and keep markers that differ in English different in Icelandic: [EX Q] and \
[EX A] can become [DÆMI SP] and [DÆMI SV], never the same thing."""

# v3: the base rules say both "preserve every number exactly" and "decimal
# comma", and v2 item 25 kept "101.325 kPa" in prose, which an Icelandic reader
# takes as one hundred and one thousand.
NUMBERS = """\
In running text, keep every value but write it the Icelandic way: a decimal \
comma and a period between thousands, so 101.325 kPa becomes 101,325 kPa and \
1,500 becomes 1.500. Inside code, LaTeX, formulas, tables of data and any \
machine-read format, keep the numbers exactly as written."""

# v3: v2 item 15 wrote "Við the vegur" for "by the way", and the first v3 run
# left a BioASQ context passage (excerpts from papers) wholly in English. The
# harness checks for both and retries (postprocess.english_leaks, untranslated).
NO_ENGLISH = """\
Leave no English words in Icelandic sentences. Idioms and fillers such as "by \
the way", "of course" or "in other words" get their Icelandic equivalents. \
Excerpts, context passages, quotations, examples and documents that a turn \
contains are translated like the rest of it. English stays only where the \
rules above keep it verbatim (code, names, literal strings the task inspects) \
and inside the (e. ...) brackets."""

# the plain arm has no brackets to allow
NO_ENGLISH_PLAIN = NO_ENGLISH.replace(" and inside the (e. ...) brackets.", ".")
assert NO_ENGLISH_PLAIN != NO_ENGLISH

# v3: the bracket is now strictly once per term per turn; v2 item 11 bracketed
# "P-bodies" 38 times in one turn. postprocess.first_gloss_only enforces it.
# v4 (30 Oct 2026, the user's decision): when the glossary lists a term but no
# entry fits its meaning here, and the model is not certain of the Icelandic
# word for that meaning, the term stays in English in quotation marks. v3 wrote
# "mannvirki" (a construction) for anatomical structures and "netnám"
# (e-learning) for online learning; a wrong Icelandic word is worse than the
# English one. The bracket stays for terms the bank does not have at all.
TERMINOLOGY = """\
Technical terms need particular care. Many fields have established Icelandic \
terms that are not what a literal translation would give, and an invented term \
that looks established is worse than an honest gap. For every technical term, \
whether from mathematics, the sciences, medicine, computing, engineering, \
economics, law or any other specialised field:
- when the glossary below has a fitting entry, or you know the established \
Icelandic term, use it, inflected as the sentence requires, and use the same \
word every time the term recurs;
- when the glossary lists the term but none of its entries fits the meaning \
here, and you are not certain of the established Icelandic term for this \
meaning, do not translate the term: write the English term in Icelandic \
quotation marks, „online learning“, wherever it occurs, with no bracket. A \
wrong Icelandic word is worse than the English one;
- when the glossary has no entry for the term and you know no established \
Icelandic term, write the best Icelandic rendering you can and put the English \
term after it in brackets: "Icelandic rendering (e. English term)";
- the bracket goes after the first occurrence of the term in a turn and \
nowhere else in that turn, however often the term recurs. A new turn, user or \
assistant, starts afresh: the term gets its bracket again at its first \
occurrence there;
- never add the bracket to a term you are sure of, and leave a technical term \
in English only in the quoted form above.
The bracket marks a real gap in Icelandic terminology. It is not for words an \
educated Icelandic reader of the field already knows, and most conversations \
need few brackets or none."""

# v3: the harness finds the terms (termbank/autolookup.py) and the model no
# longer calls a tool. The rules below answer the v2 review: an entry used in
# the wrong sense (item 17: the bank's only "reactor" is kjarnaofn, a nuclear
# reactor, used for a stirred chemical reactor) and the headword taken over a
# synonym the field uses (rated item i006: gruggandi þáttur, where the
# statistics word truflandi þáttur is listed with it).
GLOSSARY = """\
After the conversation you get a glossary from Íðorðabankinn, the termbank of \
the Árni Magnússon Institute for Icelandic Studies: the Icelandic entries for \
the English terms the harness found in the conversation. It found them \
automatically, so the glossary can contain words that are not technical here \
and senses that do not apply. It names the conversation's likely fields and \
lists entries from those fields first; each entry shows the collections it \
comes from and their field.

How to use the glossary:
- Use an entry only when its meaning matches the meaning of the English term \
in this conversation. The bank sometimes has only another sense: its only \
"reactor" is kjarnaofn, a nuclear reactor, which is wrong for a chemical \
reactor, which is a hvarfkútur. When no entry fits, use the Icelandic term \
for this meaning only if you are certain of it; otherwise keep the English \
term in quotation marks, as the rule on technical terms says.
- The words of one entry, separated by "/", are the bank's headword and its \
synonyms, and the bank accepts all of them. The first is not preferred. \
Choose the word that is established in this conversation's field.
- Prefer an entry from the conversation's field. When the glossary says no \
entry is from those fields, the entries are other fields' words: use one only \
if it is also right here.
- Ordinary words in their everyday sense ("set the table", "a good point") are \
translated as ordinary words, even when the glossary has a technical entry for \
them.
- An entry marked "preferred for this field by a reviewer" overrides the \
others for that term: use it. An entry marked "keep in English" means: write \
the English term in quotation marks wherever it occurs, with no bracket.
- A term translated with a fitting entry gets no English bracket."""

FINAL = """\
Translate the conversation now, following every instruction above. Return \
only the translation, in the USER:/ASSISTANT: format."""


def repair_message(leaks, copied_words=0):
    """The follow-up when the harness finds English left in a translation."""
    lines = ["Your translation still contains English:"]
    if leaks:
        shown = ", ".join(f"„{x.lower()}“" for x in dict.fromkeys(leaks))
        lines.append(f"- English words inside Icelandic sentences: {shown}")
    if copied_words:
        lines.append(f"- passages left in English ({copied_words} words copied from the source)")
    lines.append("Return the whole translation again with these parts in Icelandic and everything "
                 "else unchanged, in the USER:/ASSISTANT: format.")
    return "\n".join(lines)


def system_prompt(domain, glossary=True, terminology=True):
    """terminology=False is the plain arm: no term rules, and so no glossary either."""
    policy = DOMAIN_POLICY.get(domain, "faithful")
    parts = [ROLE, "", TRANSLATE_WHAT, "", NUMBERS, "", NO_ENGLISH if terminology else NO_ENGLISH_PLAIN, "",
             CONSTRAINTS, "", LABELS, "", MARKERS, "", SAFETY]
    if terminology:
        parts += ["", TERMINOLOGY]
    if glossary and terminology:
        parts += ["", GLOSSARY]
    if policy == "tooluse":
        parts += ["", TOOLUSE]
    if "localized" in policy:
        parts += ["", LOCALIZE]
    if "skip" in policy:
        parts += ["", SKIP_LABELS]
    parts += ["", FMT_LABELS, "", OUTPUT_ONLY]
    return "\n".join(parts)


def build_source(messages):
    mark = lambda r: "USER:" if r == "user" else "ASSISTANT:"
    return "\n\n".join(f"{mark(m['role'])}\n{m['content']}" for m in messages)


def user_message(messages, glossary_text=None, fields=None):
    """The one user message: the conversation, then the glossary (closest to
    where the translation starts), then the instruction to begin."""
    parts = [build_source(messages)]
    if glossary_text is not None:
        head = "=== Íðorðabankinn glossary"
        head += f" (likely fields: {', '.join(fields)})" if fields else ""
        head += ". Use an entry only where its meaning matches the text. ==="
        parts += ["", head, glossary_text or "(no entries found)", "=== end of glossary ==="]
    else:
        # without the glossary block nothing marked where the conversation ends,
        # and the plain arm translated FINAL into 6% of its rows (6 Nov 2026)
        parts += ["", "=== end of conversation ==="]
    parts += ["", FINAL]
    return "\n".join(parts)


if __name__ == "__main__":
    print(system_prompt("Science"))
