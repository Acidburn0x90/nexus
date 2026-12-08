# AGENTS.md — `nexus`

## Overview
`nexus` is a multi-model CLI/TUI harness entrypoint, specialist intent router, and live delegation tree visualizer (`~/.local/state/nexus/events.jsonl`), with SIM/CRSI self-improvement, Harness² recursion, and Assay receipts.

## Non-Inferable Commands & Checks
- Unit tests: `python3 -m pytest tests/` (`pyproject.toml` sets `pythonpath = ["."]` and `testpaths = ["tests"]`).
- Validate routes: `nexus routes --validate [--local]`
- Environment audit: `nexus doctor [--prune-events] [--clean-stale]`
- Native C99 hot path: `make -C native` builds `native/libnexus_fast.so` (git-ignored; `NEXUS_DISABLE_NATIVE=1` disables).
- Harness² & SIM/CRSI: `nexus harness [status|init|skills|hooks]`, `nexus h2 [run|experience|promote]`, `nexus sim [init|show|validate|compact]`, `nexus evolve [--scope routes|prompts|harness|full|polyglot] [--soft-hurt] [--dry-run --rounds 1]`, `nexus sleep [status|run|adopt|reject]`, `nexus probe-refine <path>`, `nexus trials [list|create|record|eval|promote|retire]`.
- Profiles & Assay: `nexus profile [list|show|init]`, `nexus stats --by [profile|route|model]`, `nexus bench --profiles ... --split held-out`, `nexus errata [list|add|summary]`, `nexus assay [core|isa|shadow|specbench]`.

## Locked Security & Firewall Invariants
- `IMMUTABLE_LOCKED_FILES` (inherited by all `ScopePolicy` presets in `config/policies/*.json`): `nexus/{sim,evolve,drops,assay,errata,contract,harness,harness2,tools,airlock,sleep,trials,probe_refine,shadow_prefill}.py`, `config/harness/hooks.json`, `config/sim_policy.json`, `config/policies/`, `config/evals/`, `tests/`, `.git/`, `.env`.
- Evolve/held-out firewall (`config/evals/routing_benchmark.json`): duplicate or overlapping task IDs are rejected at load time. Held-out outcomes never enter proposer/selector prompts or `sim.json`.
- `NEXUS_DROP_DIR` overrides `DEFAULT_DROP_DIR` (`~/.local/share/nexus/drops/`); `NEXUS_PROTECTED_PATHS` blocks artifact writes into sensitive trees; `NEXUS_SIM_PATH` overrides `sim.json`.
- `~/.config/nexus/routes.json` overrides committed `config/routes.json`; keep machine-specific hosts/endpoints there.

## Output, CLI & Verbosity Contract
- Streams: `stdout` = model answer / JSON only; `stderr` = status lines (`nexus.visualizer.status_line`), spinner, receipts, delegation tree.
- Subparser flags duplicating globals (`-v`, `-q`, `--no-color`, `--dry-run`, `-r`, `--profile`, `--sticky`) must use `default=argparse.SUPPRESS`.
- `--envelope` emits `nexus-cli/v1` 5-key JSON envelopes with semantic exits `0/1/2/3/4/5`.
- Assay receipts (`nexus-assay/v1`, SHA-256 byte-bound): empty stages return `UNMEASURED`; verifier-free behavioral wins report `CONTRASTIVE_PASS`; deterministic checks report `PASS`.

## TUI Launch, State & Textual 8.2.8 Quirks
- Bare `nexus` launches `NexusApp` only when both `stdin` and `stdout` are TTYs; pipes/`cron`/`--repl` use `run_repl()`. `ImportError` on `nexus.tui` degrades to REPL.
- `--theme` and `--no-sidebar` on `nexus tui` override for that run without rewriting `~/.local/state/nexus/tui.json`; `--dry-run` pins `use_llm=False`.
- Never compare `widget.styles.height` (`Scalar`) to an `int` (causes reflow on every keystroke).
- Override `Button.-style-default:hover` (not `Button:hover`), set `pointer: default`, and `active_effect_duration = 0` for borderless tab buttons.
- Keep timers on demand; read `events.jsonl` via `read_events(limit=N)`; escape interpolated text with `rich.markup.escape`; guard unmounted queries with `NoMatches`.
- Themes must be registered in both `NEXUS_THEMES` and `THEME_ORDER` (`nexus/tui/themes.py`), using theme variables only in `styles.tcss`.
- Actions live in `NexusApp.BINDINGS`; keymap includes `Ctrl+Y` (Plan/Build), `Ctrl+G` (WebUI/CLI), `Ctrl+B` (sidebar), `Ctrl+O` (tools), `Ctrl+K` (routes), `Ctrl+L` (sessions), `Ctrl+T` (theme), `Ctrl+Q` / double `Ctrl+C` (quit).
