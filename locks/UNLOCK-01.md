# Unlock 01
Date: 2026-12-21
User approval: 2026-12-21. Answer to the question about the next step: "Privacy fix + readable README (Recommended)". Message of 17:35: "i would still like it technical and fact based, but not too ai slop ish. just right like a proper documentation from human." The part about the working-copy path in two result files was not carried out (DEC-94 (d)).
Failed check or defect: no GATE failed. Defect in documentation (named by Claude, DEC-94 (a)): the README said that its commands had not been run from a fresh clone, which was no longer true; it had no table of API routes; process words in its first screen. The PLAN has no rule for a change of documentation only; the user approved the unlock.
Cause: the README was written before the fresh-clone test of 2026-12-21 and for readers who knew the plan.
Locked path: README.md (locks/P11.sha256)
Fix: README.md written again as plain project documentation; claims, results and limits keep the text and numbers of v1.0 (DEC-94 (b)).
Checks run again: G11.1 PASS: 21 blocks, 0 problems.; G11.2 PASS; weights check ok; tests of P11, locks and P10 lock: 241 passed in 16.61s; whole suite: 3590 passed, 44 warnings in 451.22s (0:07:31); sha256sum -c locks/P11.sha256 ok.
RECORD values changed: none (README.md sha256 e94219f3963fa86d -> 65fd4abe02894058; no result file changed)
New tag: lock-P11.u01 (and the release tag v1.0.1)
