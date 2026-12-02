# Standing engineering memory
- Minimal Ponytail diffs; prefer stdlib and existing project patterns.
- Write atomically: sibling temp file, flush, then `os.replace`.
- Keep stdout for data and stderr for logs; exit 0 only on real success.
- Add focused regressions and run relevant tests to a verified exit 0.
- Keep renderers exact-width; truncate instead of overflowing.
- Mark shortcuts `ponytail:` and disclose unverified behavior.
