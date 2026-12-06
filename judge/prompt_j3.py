"""Judge prompt j3 (5 Dec 2026): j2 plus the user's ruling that an English term kept in quotation
marks is fine, as the v4 translation rule allows („online learning“). Everything else as j2."""
import prompt_j2 as P2

VERSION = "j3"
QUOTES = ('An English term in brackets after the Icelandic term, such as "ílag (e. input)", is acceptable, '
          'and so is an English term kept in quotation marks in place of an Icelandic one, such as „online learning“. '
          'Neither counts against a translation: treat such a term as equal to a correct Icelandic rendering of it.')
assert P2.BRACKETS in P2.SYSTEM
ACC_OLD = "nothing is added or dropped; no prose is left in English."
ACC_NEW = ("nothing is added or dropped; no prose is left in English (a single term kept in English in quotation "
           "marks or given in brackets is not untranslated prose).")
assert ACC_OLD in P2.SYSTEM
SYSTEM = P2.SYSTEM.replace(P2.BRACKETS, QUOTES).replace(ACC_OLD, ACC_NEW)
SCHEMA = P2.SCHEMA
user_message = P2.user_message
parse = P2.parse


def body(model, effort, en, a, b, lookup, max_tokens=8000):
    return P2.body(model, effort, en, a, b, lookup, max_tokens=max_tokens, system=SYSTEM)
