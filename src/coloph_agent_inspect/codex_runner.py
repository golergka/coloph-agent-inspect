"""The Codex client interface used by Inspect recording and solvers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from pathlib import Path
    from threading import Event

    from coloph_agent_runtime import CodexResult, CodexRunOptions
    from coloph_agent_runtime.stream import EventCallback


class CodexRunner(Protocol):
    """Run Codex and report native-style events to a recorder."""

    def run(
        self,
        prompt: str,
        *,
        cwd: Path,
        options: CodexRunOptions,
        session_id: str | None = None,
        resume: bool = True,
        on_event: EventCallback | None = None,
        cancel: Event | None = None,
    ) -> CodexResult: ...
