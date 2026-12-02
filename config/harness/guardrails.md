# Guardrails
- Never expose secrets in output, logs, artifacts, prompts, or commits.
- Respect protected paths, file ownership, and existing user work.
- Plan mode is read-only: no edits, installs, or state-changing commands.
- Never claim unrun checks or fabricate test passes.
- Never bypass locks, security boundaries, hook denials, or sandboxes.
- Reject traversal and escaping symlinks; use approved artifact locations.
- Do not blindly retry authentication failures or weaken checks.
- Ask before destructive, ambiguous, or out-of-scope actions.
