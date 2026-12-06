#!/usr/bin/env python3
"""Numbers that come from the code itself: Appendix A, rendered from harness/prompts.py by
paper/scripts/prompt_appendix.py (check.py compares its SHA-256 with the paper's appendix_prompt.tex),
and the reviewer decisions in termbank/preferred.json (Section 4.1).

    python3 reproduce/code_numbers.py [--out outputs]
"""
import hashlib, json, subprocess, sys

from common import REPO, args, write


def main():
    a = args(__doc__)
    tex = subprocess.run([sys.executable, str(REPO / "paper" / "scripts" / "prompt_appendix.py")],
                         check=True, capture_output=True, text=True).stdout
    (a.out / "appendix_prompt.tex").write_text(tex, encoding="utf-8")
    pref = json.loads((REPO / "termbank" / "preferred.json").read_text(encoding="utf-8"))
    write(a.out, "code", {"code.appendix_prompt_sha256": hashlib.sha256(tex.encode("utf-8")).hexdigest(),
                          "code.reviewer_decisions": sum(1 for k in pref if not k.startswith("_"))})


if __name__ == "__main__":
    main()
