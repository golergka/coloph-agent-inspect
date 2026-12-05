"""Converters for Codex run records and an Inspect solver."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from os.path import relpath
from pathlib import Path
from tempfile import mkdtemp
from threading import Event as CancelEvent
from typing import TYPE_CHECKING

from inspect_ai.event import Event, InfoEvent, ToolEvent
from inspect_ai.log import EvalError
from inspect_ai.model import ChatMessage, ChatMessageAssistant, ChatMessageSystem, ChatMessageUser, ModelOutput, ModelUsage
from inspect_ai.solver import Generate, Solver, TaskState, solver
from pydantic import JsonValue

from .codex_runner import CodexRunner
from .export import export_trial
from .native import codex_event
from .recording import CodexRecord, read_events, record_codex
from .tool_events import record_event
from .usage import record_sample_usage

if TYPE_CHECKING:
    from coloph_agent_runtime import CodexRunOptions
    from inspect_ai.scorer import Score


def recorded_output(record: CodexRecord) -> ModelOutput:
    model = record.model or "codex"
    usage = None
    if any(value is not None for value in (
        record.input_tokens, record.cached_input_tokens, record.output_tokens,
    )):
        usage = ModelUsage(
            input_tokens=record.input_tokens or 0, output_tokens=record.output_tokens or 0,
            input_tokens_cache_read=record.cached_input_tokens,
            total_tokens=(record.input_tokens or 0) + (record.output_tokens or 0),
        )
    return ModelOutput(model=model, completion=record.output or "", usage=usage,
                       time=record.elapsed_seconds)


def recorded_metadata(record: CodexRecord) -> dict[str, JsonValue]:
    return record.model_dump(mode="json", exclude={"prompt", "output"})


def recorded_events(directory: Path, record: CodexRecord) -> list[Event]:
    events: list[Event] = []
    for line, source in enumerate(read_events(directory), start=1):
        observed = source.get("observed_at")
        timestamp = datetime.fromisoformat(observed) if isinstance(observed, str) else record.started_at
        event = codex_event(source, timestamp, working_start=max(0, (timestamp - record.started_at).total_seconds()), metadata={
            "source_file": "codex.jsonl", "source_line": line,
            "timestamp_source": "observed by recorder" if observed else "run start; per-event wall clock unavailable",
        })
        if event is not None:
            events.append(event)
    source_tools = session_tools(directory, record)
    normalized_tools = [event for event in events if isinstance(event, ToolEvent)]
    if source_tools:
        if len(source_tools) == len(normalized_tools):
            events = [event for event in events if not isinstance(event, ToolEvent)]
        events.extend(source_tools)
        events.sort(key=lambda event: event.timestamp)
    if record.error is not None:
        events.append(InfoEvent(source="Coloph", timestamp=record.completed_at, data=record.error.message))
    return events


def session_tools(directory: Path, record: CodexRecord) -> list[ToolEvent]:
    """Recover tool calls and responses from the original session, by call ID."""
    session = record.artifacts.get("session")
    if not session:
        return []
    calls: dict[str, ToolEvent] = {}
    for line in (directory / session).read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        item = entry.get("payload", {})
        if entry.get("type") != "response_item":
            continue
        kind, call_id = item.get("type"), item.get("call_id")
        if not isinstance(call_id, str):
            continue
        if kind in ("custom_tool_call", "function_call"):
            timestamp = datetime.fromisoformat(entry["timestamp"])
            arguments = item.get("input", item.get("arguments", ""))
            calls[call_id] = ToolEvent(id=call_id, function=item.get("name", "tool"),
                arguments={"input": arguments}, timestamp=timestamp,
                working_start=max(0, (timestamp - record.started_at).total_seconds()),
                metadata={"source_file": session, "source": "original Codex session"})
        elif kind in ("custom_tool_call_output", "function_call_output") and call_id in calls:
            output = item.get("output", "")
            if isinstance(output, list) and all(isinstance(part, dict) and isinstance(part.get("text"), str) for part in output):
                calls[call_id].result = "\n".join(part["text"] for part in output)
            else:
                calls[call_id].result = output if isinstance(output, str) else json.dumps(output)
    return list(calls.values())


def session_messages(directory: Path, record: CodexRecord) -> list[ChatMessage]:
    """Read the actual conversation messages from a captured Codex session."""
    session = record.artifacts.get("session")
    if not session:
        return []
    messages = []
    for line in (directory / session).read_text(encoding="utf-8").splitlines():
        entry = json.loads(line)
        item = entry.get("payload", {})
        if entry.get("type") != "response_item" or item.get("type") != "message":
            continue
        parts = [part["text"] for part in item.get("content", []) if isinstance(part.get("text"), str)]
        if not parts:
            continue
        content = "\n\n".join(parts)
        if item.get("role") in ("developer", "system"):
            messages.append(ChatMessageSystem(content=content))
        elif item.get("role") == "user":
            messages.append(ChatMessageUser(content=content))
        elif item.get("role") == "assistant":
            messages.append(ChatMessageAssistant(content=content, model=record.model))
    return messages


def recorded_messages(
    directory: Path, record: CodexRecord, events: Sequence[Event],
    input_messages: Sequence[ChatMessage],
) -> list[ChatMessage]:
    """Use the original session when available, or replay recorded assistant messages."""
    if messages := session_messages(directory, record):
        return messages
    responses = [
        event.data for event in events
        if isinstance(event, InfoEvent) and event.source == "Codex message" and isinstance(event.data, str)
    ]
    if not responses and record.output:
        responses.append(record.output)
    return [
        *input_messages,
        *(ChatMessageAssistant(content=text, model=record.model) for text in responses),
    ]


def export_codex(
    directory: Path, destination: Path, *, task: str, trial_id: str,
    scores: dict[str, Score] | None = None,
    infrastructure_error: EvalError | None = None,
    artifacts: Mapping[str, str] | None = None,
) -> Path:
    record = CodexRecord.read(directory)
    error = infrastructure_error
    if error is None and record.error is not None and scores is None:
        message = record.error.message
        error = EvalError(message=message, traceback=message, traceback_ansi=message)
    metadata = recorded_metadata(record)
    metadata["record_directory"] = relpath(directory, destination.parent)
    if artifacts is not None:
        metadata["benchmark_artifacts"] = dict(artifacts)
    events = recorded_events(directory, record)
    messages = recorded_messages(directory, record, events, [ChatMessageUser(content=record.prompt)])
    return export_trial(
        destination, task=task, trial_id=trial_id, prompt=record.prompt,
        output=recorded_output(record), events=events, messages=messages,
        scores=scores, error=error, metadata=metadata,
        started_at=record.started_at, completed_at=record.completed_at,
    )


@solver
def codex_solver(
    *,
    cwd: Path | Callable[[TaskState], Path],
    records: Path,
    options: CodexRunOptions | None = None,
    client: CodexRunner | None = None,
    session_capture: Callable[[str, Path], None] | None = None,
) -> Solver:
    """Run Coloph inside an Inspect task, leaving scoring to that task."""
    from coloph_agent_runtime import CodexClient, CodexRunOptions

    runtime = client if client is not None else CodexClient()
    run_options = options if options is not None else CodexRunOptions(skip_git_repo_check=True, capture_events=False)
    records.mkdir(mode=0o700, parents=True, exist_ok=True)
    workspace_lock = asyncio.Lock()

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        directory = Path(mkdtemp(prefix="trial-", dir=records))
        prompt = "\n\n".join(message.text for message in state.messages)
        workspace = cwd(state) if callable(cwd) else cwd

        async def run() -> None:
            cancel = CancelEvent()
            attempt = asyncio.create_task(asyncio.to_thread(
                record_codex, runtime, prompt, cwd=workspace, directory=directory,
                options=run_options, cancel=cancel, session_capture=session_capture,
            ))
            try:
                await asyncio.shield(attempt)
            except asyncio.CancelledError:
                cancel.set()
                await asyncio.gather(attempt, return_exceptions=True)
                raise

        try:
            if callable(cwd):
                await run()
            else:
                async with workspace_lock:
                    await run()
        finally:
            if (directory / "run.json").is_file():
                record = CodexRecord.read(directory)
                state.output = recorded_output(record)
                state.metadata.update(recorded_metadata(record))
                state.metadata["record_directory"] = directory.name
                state.metadata["session_id"] = record.session_id
                if state.output.usage is not None:
                    record_sample_usage(state.output.model, state.output.usage)
                events = recorded_events(directory, record)
                state.messages = recorded_messages(directory, record, events, state.messages)
                for event in events:
                    record_event(event)
        return state

    return solve
