#!/usr/bin/env python
"""P11.E (DEC-92): helpers of the installer. Run in the repository root.

  python scripts/p11e_record.py status               STATUS.md: the rows P11.3, G11.1 and G11.2 name scripts/trace_results.py and the new sha256 values
  python scripts/p11e_record.py diff-check OLD NEW   docs/results.md before and after the rename: the same number of lines, and only lines that named the script differ

Exit codes: 0 ok, 1 a stop.
"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

PAT = re.compile(r"(scripts/)?\btrace\.py")
OLD_NAME, NEW_NAME = "scripts/trace.py", "scripts/trace_results.py"
RENAME_NOTE = "renamed from scripts/trace.py in P11.E, DEC-92"


def rename_text(text: str) -> str:
    """Every 'trace.py' that is a whole word (with or without 'scripts/') becomes 'trace_results.py'. 'test_p11b_trace.py' is left alone."""
    return PAT.sub(lambda m: (m.group(1) or "") + "trace_results.py", text)


def diff_problems(old: str, new: str) -> list[str]:
    ol, nl = old.split("\n"), new.split("\n")
    if len(ol) != len(nl):
        return [f"the number of lines changed: {len(ol)} before, {len(nl)} after"]
    out = []
    for i, (a, b) in enumerate(zip(ol, nl), start=1):
        if a != b and b != rename_text(a):
            out.append(f"line {i} changed in another way than the rename")
    return out


def sha16(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def update_status(text: str, trace_sha: str, readme_sha: str) -> str:
    old3 = "scripts/trace.py (G11.1 PASS)"
    if old3 in text:
        if text.count(old3) != 1:
            raise ValueError("STATUS.md has the text 'scripts/trace.py (G11.1 PASS)' more than once")
        text = text.replace(old3, f"scripts/trace_results.py (G11.1 PASS; {RENAME_NOTE})")
    elif "scripts/trace_results.py (G11.1 PASS" not in text:
        raise ValueError("STATUS.md has no row P11.3 with the text 'scripts/trace.py (G11.1 PASS)'")
    p1 = re.compile(r"(\| G11\.1 \|[^\n]*?\(sha256 )[0-9a-f]{16}(\))")
    if len(p1.findall(text)) != 1:
        raise ValueError("STATUS.md: the row G11.1 does not hold exactly one '(sha256 <16 hex>)'")
    text = p1.sub(lambda m: m.group(1) + trace_sha + m.group(2), text)
    p2 = re.compile(r"(\| G11\.2 \|[^\n]*?README\.md sha256 )[0-9a-f]{16}")
    if len(p2.findall(text)) != 1:
        raise ValueError("STATUS.md: the row G11.2 does not hold exactly one 'README.md sha256 <16 hex>'")
    return p2.sub(lambda m: m.group(1) + readme_sha, text)


def main(argv):
    if len(argv) >= 2 and argv[1] == "status":
        sp = Path("STATUS.md")
        if not sp.is_file():
            print("STOP: STATUS.md is missing (run this in the repository root).")
            return 1
        try:
            new = update_status(sp.read_text(encoding="utf-8"), sha16("docs/results/P11_trace.json"), sha16("README.md"))
        except (ValueError, OSError) as e:
            print(f"STOP: {e}")
            return 1
        sp.write_text(new, encoding="utf-8")
        print("STATUS.md: rows P11.3, G11.1 and G11.2 updated.")
        return 0
    if len(argv) == 4 and argv[1] == "diff-check":
        probs = diff_problems(Path(argv[2]).read_text(encoding="utf-8"), Path(argv[3]).read_text(encoding="utf-8"))
        if probs:
            print("STOP: docs/results.md changed in more than the rename:\n  " + "\n  ".join(probs[:10]))
            return 1
        n = sum(1 for a, b in zip(Path(argv[2]).read_text(encoding="utf-8").split("\n"), Path(argv[3]).read_text(encoding="utf-8").split("\n")) if a != b)
        print(f"docs/results.md: {n} lines changed, all of them only by the rename.")
        return 0
    print(__doc__)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
