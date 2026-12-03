"""Headless tests for the TUI Agent Harness mode (plan / build).

Every app is built with `dry_run=True` and with all persistent state redirected
into `tmp_path`, so a run never touches `~/.local/state/nexus` or
`~/.config/nexus`. The async Textual driver is entered with `asyncio.run(...)`
inside a plain sync test, so no `pytest-asyncio` plugin is required.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import time

from textual.widgets import Input, Static

from nexus.backends import ExecutionResult
from nexus.sessions import (
    DEFAULT_TUI_CONFIG,
    TuiSession,
    load_sessions,
    load_tui_config,
    new_session,
    normalize_agent_mode,
    save_sessions,
    save_tui_config,
)
import nexus.tui.app as tui_app
from nexus.tui.app import NexusApp
from nexus.tui.modals import HelpModal
from nexus.tui.widgets import (
    AssistantMessageCard,
    ComposerBox,
    ThinkingDots,
    ThinkingGroup,
    ToolActivityGroup,
    _thinking_markup,
)

ROUTES_PATH = Path(__file__).resolve().parents[1] / "config" / "routes.json"


def make_app(tmp_path: Path, **overrides: object) -> NexusApp:
    """Build a fully isolated, dry-run Nexus app rooted at `tmp_path`."""
    kwargs: dict[str, object] = {
        "events_path": tmp_path / "events.jsonl",
        "sessions_path": tmp_path / "tui_sessions.json",
        "config_path": tmp_path / "tui.json",
        "square_path": tmp_path / "square.jsonl",
        "board_path": tmp_path / "BOARD.md",
        "history_path": tmp_path / "history",
        "routes_path": ROUTES_PATH,
        "dry_run": True,
        "ui_mode": "cli",
    }
    kwargs.update(overrides)
    return NexusApp(**kwargs)  # type: ignore[arg-type]


async def wait_until(pilot, predicate, timeout: float = 8.0, interval: float = 0.05) -> bool:
    """Poll `predicate` while letting the Textual event loop advance."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        await pilot.pause(interval)
    return predicate()


async def submit(pilot, app: NexusApp, text: str) -> None:
    """Put `text` in the composer and press Enter like a user would."""
    composer = app.query_one(ComposerBox)
    composer.input.load_text(text)
    await pilot.pause()
    await pilot.press("enter")
    await pilot.pause()


def mode_text(app: NexusApp) -> str:
    return str(app.query_one("#composer-mode", Static).content)


def note_texts(app: NexusApp) -> list[str]:
    return [str(note.content) for note in app.query(".system-note")]


def geo_ok(widget) -> bool:
    return widget.is_mounted and widget.region.width > 0 and widget.region.height > 0


def test_agent_mode_normalization_defaults_to_build() -> None:
    assert normalize_agent_mode("plan") == "plan"
    assert normalize_agent_mode("PLAN") == "plan"
    assert normalize_agent_mode(" build ") == "build"
    assert normalize_agent_mode(None) == "build"
    assert normalize_agent_mode("bogus") == "build"
    assert new_session().agent_mode == "build"
    assert TuiSession(
        id="tui_x", title="x", created_at=0.0, updated_at=0.0, agent_mode="plan"
    ).agent_mode == "plan"
    assert TuiSession(
        id="tui_y", title="y", created_at=0.0, updated_at=0.0, agent_mode="nonsense"
    ).agent_mode == "build"


def test_session_and_config_round_trip_agent_mode(tmp_path: Path) -> None:
    sessions_path = tmp_path / "tui_sessions.json"
    config_path = tmp_path / "tui.json"

    # Legacy documents (no agent_mode key) migrate to build mode.
    sessions_path.write_text(
        json.dumps(
            [
                {
                    "id": "tui_legacy",
                    "title": "Legacy",
                    "created_at": 1.0,
                    "updated_at": 1.0,
                    "items": [],
                }
            ]
        ),
        encoding="utf-8",
    )
    legacy = load_sessions(sessions_path)
    assert len(legacy) == 1
    assert legacy[0].agent_mode == "build"

    legacy[0].agent_mode = "plan"
    save_sessions(legacy, sessions_path)
    persisted = json.loads(sessions_path.read_text(encoding="utf-8"))
    assert persisted[0]["agent_mode"] == "plan"
    assert load_sessions(sessions_path)[0].agent_mode == "plan"

    # A corrupt session value is repaired on load instead of raising.
    persisted[0]["agent_mode"] = "sideways"
    sessions_path.write_text(json.dumps(persisted), encoding="utf-8")
    assert load_sessions(sessions_path)[0].agent_mode == "build"

    # The config carries the last manual toggle and defaults to build.
    assert DEFAULT_TUI_CONFIG["agent_mode"] == "build"
    assert load_tui_config(config_path)["agent_mode"] == "build"
    config_path.write_text(json.dumps({"agent_mode": "plan"}), encoding="utf-8")
    assert load_tui_config(config_path)["agent_mode"] == "plan"
    save_tui_config({"agent_mode": "garbage"}, config_path)
    assert load_tui_config(config_path)["agent_mode"] == "build"


def test_ctrl_y_toggles_plan_badge_and_persists(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = make_app(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await wait_until(pilot, lambda: bool(app.query(ComposerBox)), 3.0)
            composer = app.query_one(ComposerBox)
            composer.focus_input()
            await pilot.pause()

            assert app.agent_mode == "build"
            assert "PLAN" not in mode_text(app)

            await pilot.press("ctrl+y")
            assert await wait_until(pilot, lambda: app.agent_mode == "plan", 3.0)
            await pilot.pause()
            assert app.active_session.agent_mode == "plan"
            assert "PLAN" in mode_text(app)
            saved = json.loads((tmp_path / "tui.json").read_text(encoding="utf-8"))
            assert saved["agent_mode"] == "plan"
            saved_sessions = json.loads(
                (tmp_path / "tui_sessions.json").read_text(encoding="utf-8")
            )
            assert saved_sessions[0]["agent_mode"] == "plan"

            await pilot.press("ctrl+y")
            assert await wait_until(pilot, lambda: app.agent_mode == "build", 3.0)
            await pilot.pause()
            assert "PLAN" not in mode_text(app)
            saved = json.loads((tmp_path / "tui.json").read_text(encoding="utf-8"))
            assert saved["agent_mode"] == "build"

    asyncio.run(scenario())


def test_agent_mode_launch_override_applies_without_rewriting_config(
    tmp_path: Path,
) -> None:
    (tmp_path / "tui.json").write_text(
        json.dumps({"agent_mode": "build"}), encoding="utf-8"
    )

    async def scenario() -> None:
        app = make_app(tmp_path, agent_mode="plan")
        async with app.run_test(size=(120, 40)) as pilot:
            await wait_until(pilot, lambda: bool(app.query(ComposerBox)), 3.0)
            await pilot.pause()
            assert app.agent_mode == "plan"
            assert "PLAN" in mode_text(app)
            saved = json.loads((tmp_path / "tui.json").read_text(encoding="utf-8"))
            assert saved["agent_mode"] == "build"

    asyncio.run(scenario())


def test_slash_plan_and_build_commands(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = make_app(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await wait_until(pilot, lambda: bool(app.query(ComposerBox)), 3.0)

            await submit(pilot, app, "/plan")
            assert app.active_session.agent_mode == "plan"
            assert "PLAN" in mode_text(app)

            await submit(pilot, app, "/build")
            assert app.active_session.agent_mode == "build"
            assert "PLAN" not in mode_text(app)

    asyncio.run(scenario())


def test_slash_harness_and_skills(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = make_app(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await wait_until(pilot, lambda: bool(app.query(ComposerBox)), 3.0)

            await submit(pilot, app, "/harness")
            assert await wait_until(
                pilot, lambda: any("HARNESS" in t for t in note_texts(app)), 4.0
            )
            harness_note = next(t for t in note_texts(app) if "HARNESS" in t)
            assert "components" in harness_note.lower()
            assert "tdd-workflow" in harness_note

            await submit(pilot, app, "/skills")
            assert await wait_until(
                pilot, lambda: any(t.startswith("SKILLS") for t in note_texts(app)), 4.0
            )
            skills_note = next(t for t in note_texts(app) if t.startswith("SKILLS"))
            assert "tdd-workflow" in skills_note
            assert "code-review" in skills_note

            await submit(pilot, app, "/skill tdd-workflow")
            assert await wait_until(
                pilot,
                lambda: any(t.startswith("SKILL · TDD-WORKFLOW") for t in note_texts(app)),
                4.0,
            )
            body = next(t for t in note_texts(app) if t.startswith("SKILL · TDD-WORKFLOW"))
            assert body.strip() != "SKILL · TDD-WORKFLOW"

            await submit(pilot, app, "/skill nonexistent")
            assert await wait_until(
                pilot, lambda: any("Unknown skill 'nonexistent'" in t for t in note_texts(app)), 4.0
            )

    asyncio.run(scenario())


def test_slash_h2_runs_a_dry_harness_pass(tmp_path: Path) -> None:
    async def scenario() -> None:
        app = make_app(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await wait_until(pilot, lambda: bool(app.query(ComposerBox)), 3.0)

            await submit(pilot, app, "/h2 Audit layout")
            assert await wait_until(
                pilot, lambda: any("HARNESS² RUN" in t for t in note_texts(app)), 30.0
            )
            note = next(t for t in note_texts(app) if "HARNESS² RUN" in t)
            assert "Audit layout" in note

    asyncio.run(scenario())


def test_agent_mode_is_forwarded_to_execute_route(tmp_path: Path, monkeypatch) -> None:
    from nexus.backends import ExecutionResult

    calls: list[str] = []

    def fake_execute(trace_id, route_label, route_cfg, prompt, **kwargs):
        calls.append(str(kwargs.get("agent_mode")))
        return ExecutionResult(
            trace_id=trace_id,
            span_id="span_test",
            route=route_label,
            backend=str(route_cfg.get("backend", "opencode")),
            model=str(route_cfg.get("model", "")),
            quota_tier=str(route_cfg.get("quota_tier", "FREE")),
            status="DONE",
            output="ok",
            elapsed_ms=1,
        )

    monkeypatch.setattr("nexus.tui.app.execute_route", fake_execute)

    async def scenario() -> None:
        app = make_app(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await wait_until(pilot, lambda: bool(app.query(ComposerBox)), 3.0)

            await submit(pilot, app, "@code hello")
            assert await wait_until(pilot, lambda: bool(calls) and not app._busy, 8.0)
            assert calls[-1] == "build"

            await submit(pilot, app, "/plan")
            assert app.agent_mode == "plan"

            before = len(calls)
            await submit(pilot, app, "@code again")
            assert await wait_until(
                pilot, lambda: len(calls) > before and not app._busy, 8.0
            )
            assert calls[-1] == "plan"

    asyncio.run(scenario())


def test_layout_is_clean_at_both_sizes(tmp_path: Path) -> None:
    async def check(size: tuple[int, int]) -> None:
        app = make_app(tmp_path / f"{size[0]}x{size[1]}")
        async with app.run_test(size=size) as pilot:
            await wait_until(pilot, lambda: bool(app.query(ComposerBox)), 3.0)
            composer = app.query_one(ComposerBox)
            composer.focus_input()
            await pilot.press("ctrl+y")
            await pilot.pause()

            assert geo_ok(composer)
            assert geo_ok(composer.input)
            assert geo_ok(app.query_one("#composer-mode", Static))
            assert "PLAN" in mode_text(app)
            assert geo_ok(app.query_one("#tab-bar"))
            assert geo_ok(app.query_one("#hint-footer"))
            for note_selector in ("#composer-route", "#composer-cwd"):
                assert geo_ok(app.query_one(note_selector, Static))
            assert composer.input.text == ""

    for size in ((80, 24), (120, 40)):
        asyncio.run(check(size))


# -- 1. loading-icon glyphs and routing-indicator cleanup --------------------


def test_spinner_glyphs_are_single_cell_and_routing_indicator_clears(
    tmp_path: Path,
) -> None:
    markup = "\n".join(_thinking_markup(frame) for frame in range(12))
    assert "●" not in markup and "○" not in markup
    assert "⠋" in markup

    composer = ComposerBox()
    composer._busy_running = True
    composer._run_started = time.monotonic()
    composer._run_label = "routing @code"
    frames = []
    for frame in range(12):
        composer._spin_frame = frame
        frames.append(composer._timer_text())
    timer_text = "\n".join(frames)
    assert "●" not in timer_text and "○" not in timer_text
    assert "routing @code" in timer_text

    async def scenario() -> None:
        app = make_app(tmp_path)
        async with app.run_test(size=(120, 40)) as pilot:
            await wait_until(pilot, lambda: app._transcript() is not None, 3.0)
            session_id = app.active_id
            indicator = ThinkingDots(label="routing")
            app._transcript().mount(indicator)
            await pilot.pause()
            app._routing_indicators[session_id] = indicator

            app._mount_single(
                ToolActivityGroup(paired_thinking=True),
                AssistantMessageCard(show_thinking_dots=False),
                session_id,
                ThinkingGroup(),
            )
            await pilot.pause()

            assert session_id not in app._routing_indicators
            assert await wait_until(
                pilot,
                lambda: indicator.parent is None
                and indicator not in app._transcript().children,
                2.0,
            )

    asyncio.run(scenario())


# -- 2. AGY-style separate thinking and tools panes -------------------------


def test_thinking_group_sits_above_tools_without_duplicate_text(
    tmp_path: Path, monkeypatch
) -> None:
    def fake_execute(trace_id, route_label, route_cfg, prompt, **kwargs):
        on_stream = kwargs.get("on_stream")
        if on_stream is not None:
            on_stream("thinking", "Compare the options")
            on_stream("tool", "read app.py")
            on_stream("thinking", "Then check the tests")
            on_stream("text", "final answer")
        return ExecutionResult(
            trace_id=trace_id,
            span_id="span_test",
            route=route_label,
            backend=str(route_cfg.get("backend", "opencode")),
            model=str(route_cfg.get("model", "")),
            quota_tier=str(route_cfg.get("quota_tier", "FREE")),
            status="DONE",
            output="final answer",
            elapsed_ms=5,
        )

    monkeypatch.setattr(tui_app, "execute_route", fake_execute)

    async def scenario() -> None:
        app = make_app(tmp_path, ui_mode="webui", verbosity=1)
        async with app.run_test(size=(120, 40)) as pilot:
            await wait_until(pilot, lambda: bool(app.query(ComposerBox)), 3.0)
            await submit(pilot, app, "@code show off the panes")
            assert await wait_until(pilot, lambda: not app._busy, 8.0)
            await pilot.pause(0.2)

            thinking = list(app.query(ThinkingGroup))[-1]
            tools = list(app.query(ToolActivityGroup))[-1]
            assistant = list(app.query(AssistantMessageCard))[-1]

            assert await wait_until(
                pilot,
                lambda: thinking.region.height > 0
                and tools.region.height > 0
                and assistant.region.height > 0,
                3.0,
            )
            assert thinking.display is True
            assert tools.display is True
            assert thinking.collapsed is False
            assert tools.collapsed is False
            assert thinking.region.y < tools.region.y < assistant.region.y

            assert "Thought for" in str(thinking.title)
            assert thinking._cognitive_ms >= 0
            tool_body = str(tools._body.content)
            assert "1." in tool_body and "read app.py" in tool_body
            assert "Compare the options" not in tool_body
            assert "Then check the tests" not in tool_body

    asyncio.run(scenario())


# -- 3. help modal never wraps ----------------------------------------------


def test_help_modal_never_wraps_at_narrow_and_wide_sizes(tmp_path: Path) -> None:
    async def check(size: tuple[int, int]) -> None:
        app = make_app(tmp_path / f"{size[0]}x{size[1]}")
        async with app.run_test(size=size) as pilot:
            await wait_until(pilot, lambda: bool(app.query(ComposerBox)), 3.0)
            app.push_screen(HelpModal())
            assert await wait_until(
                pilot,
                lambda: isinstance(app.screen, HelpModal)
                and bool(app.screen.query("#help-body")),
                3.0,
            )
            await pilot.pause()

            body = app.screen.query_one("#help-body", Static)
            dialog = app.screen.query_one(".help-dialog")
            lines = str(body.content).splitlines()
            assert lines
            assert body.virtual_size.height == len(lines)
            inner_width = dialog.region.width - 4
            assert inner_width > 0
            assert all(len(line) <= inner_width for line in lines)

    for size in ((80, 24), (100, 30), (120, 40)):
        asyncio.run(check(size))


# -- 4. sticky auto-scroll ---------------------------------------------------


def test_sticky_auto_scroll_follows_output_but_respects_manual_scroll(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        app = make_app(tmp_path)
        async with app.run_test(size=(100, 24)) as pilot:
            await wait_until(pilot, lambda: app._transcript() is not None, 3.0)
            transcript = app._transcript()
            assert transcript is not None
            transcript.mount(Static("\n".join(f"line {i}" for i in range(200))))
            await pilot.pause()
            transcript.scroll_end(animate=False)
            await pilot.pause()
            assert transcript.max_scroll_y > 20

            app._auto_scroll_if_pinned()
            transcript.mount(Static("fresh streamed output"))
            await pilot.pause(0.3)
            assert transcript.scroll_y == transcript.max_scroll_y

            transcript.scroll_to(y=0, animate=False)
            await pilot.pause()
            assert transcript.scroll_y == 0
            app._auto_scroll_if_pinned()
            await pilot.pause(0.3)
            assert transcript.scroll_y == 0

    asyncio.run(scenario())
