---
name: code-review
description: Five-axis review of a diff: correctness, readability, architecture, security, performance, plus a simplicity pass.
---

# Code review

Review the diff, not the whole repo. Report findings as `file:line — issue → fix`.

## Axes
1. **Correctness** — edge cases, error paths, concurrency, off-by-one, silent failures.
2. **Readability** — naming, dead code, comment noise, consistent style.
3. **Architecture** — layering, duplication, leaky abstractions, contract changes.
4. **Security** — untrusted input, secrets, path traversal, shell injection, unsafe deserialization.
5. **Performance** — N+1 queries, unbounded reads, needless copies, hot-loop allocation.

## Simplicity pass
Delete what the standard library already provides. Flag speculative abstractions and dead flags.

## Output
- Blocking issues first, then nits. Nothing else.
- Say "no findings" when the diff is clean; do not invent work.
