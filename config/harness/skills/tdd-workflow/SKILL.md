---
name: tdd-workflow
description: Red-green-refactor loop for behavior changes; write the failing test first, then the minimal fix.
---

# TDD workflow

1. **Red** — write the smallest test that expresses the missing behavior.
2. **Verify red** — run it and confirm it fails for the right reason (not an import error).
3. **Green** — make the minimal change that passes. No refactors while red.
4. **Verify green** — rerun the test file, then the full suite.
5. **Refactor** — clean up with the tests still green.

## Rules
- One behavior per test; name it after the behavior.
- Assert on observable output, not internals.
- Never weaken an existing assertion to make a change pass.
- If the test cannot fail, it proves nothing.
