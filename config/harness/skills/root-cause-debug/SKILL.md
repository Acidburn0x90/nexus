---
name: root-cause-debug
description: Reproduce, isolate, and explain a bug before patching it; prove the fix against the original failure.
---

# Root-cause debugging

1. **Reproduce** — capture the exact command, input, and error. No reproduction, no patch.
2. **Narrow** — bisect by evidence: logs, `git bisect`, minimal script, one variable at a time.
3. **Hypothesize** — state one falsifiable cause, then design the check that disproves it.
4. **Fix the cause** — patch where the invariant broke, not where the symptom surfaced.
5. **Prove it** — rerun the reproduction, then the regression tests.

## Rules
- Never guess-and-check with edits.
- Keep the failing output verbatim in the report.
- Add a regression test that fails without the fix.
- If the cause is unknown, say so; do not ship a band-aid.
