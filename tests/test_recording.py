from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from coloph_agent_runtime import CodexClient, CodexResult, CodexRunOptions
from coloph_agent_runtime.codex import CodexInvocationError
from inspect_ai.log import read_eval_log
from inspect_ai.scorer import Score

from coloph_agent_inspect.codex import export_codex, recorded_events, session_messages
from coloph_agent_inspect.recording import CodexRecord, read_events, record_codex


class RecordingTest(unittest.TestCase):
    def test_recorded_timestamps_place_events_on_the_timeline(self):
        import json
        from datetime import datetime, timezone

        with TemporaryDirectory() as directory:
            root = Path(directory)
            event = {"type": "item.completed", "observed_at": "2026-01-01T00:00:05+00:00",
                     "item": {"type": "agent_message", "id": "1", "text": "hello"}}
            (root / "codex.jsonl").write_text(json.dumps(event) + "\n")
            record = Mock(started_at=datetime(2026, 1, 1, tzinfo=timezone.utc), error=None, artifacts={})
            actual, = recorded_events(root, record)
            self.assertEqual(actual.working_start, 5)
            self.assertEqual(actual.metadata["timestamp_source"], "observed by recorder")

    def test_original_tool_call_and_output_are_matched_by_id(self):
        import json
        from datetime import datetime, timezone
        from coloph_agent_inspect.codex import session_tools

        with TemporaryDirectory() as directory:
            root = Path(directory)
            entries = [
                {"timestamp": "2026-01-01T00:00:05Z", "type": "response_item", "payload":
                    {"type": "custom_tool_call", "call_id": "a", "name": "exec", "input": "command"}},
                {"timestamp": "2026-01-01T00:00:06Z", "type": "response_item", "payload":
                    {"type": "custom_tool_call_output", "call_id": "a", "output": [{"type": "text", "text": "done"}]}},
            ]
            (root / "session.jsonl").write_text("\n".join(map(json.dumps, entries)))
            record = Mock(started_at=datetime(2026, 1, 1, tzinfo=timezone.utc), artifacts={"session": "session.jsonl"})
            event, = session_tools(root, record)
            self.assertEqual((event.id, event.arguments, event.result, event.working_start),
                             ("a", {"input": "command"}, "done", 5))

    def test_capture_original_session_file(self):
        def invoke(prompt, *, cwd, options, on_event):
            on_event({"type": "thread.started", "thread_id": "session"})
            return CodexResult(session_id="session", model="model", response_text="answer")

        with TemporaryDirectory() as directory:
            root = Path(directory)
            client = Mock(spec=CodexClient)
            client.run.side_effect = invoke
            def capture(session_id, destination):
                self.assertEqual(session_id, "session")
                destination.write_bytes(b'{"original":true}\n')
            record = record_codex(client, "question", cwd=root, directory=root / "record",
                                  options=CodexRunOptions(), session_capture=capture)
            self.assertEqual((root / "record" / record.artifacts["session"]).read_bytes(), b'{"original":true}\n')

    def test_session_messages_use_the_original_conversation(self):
        import json

        with TemporaryDirectory() as directory:
            root = Path(directory)
            entries = [
                {"type": "response_item", "payload": {"type": "message", "role": role,
                    "content": [{"type": "input_text", "text": text}]}}
                for role, text in [("developer", "instructions"), ("user", "question"), ("assistant", "answer")]
            ]
            (root / "session.jsonl").write_text("\n".join(map(json.dumps, entries)))
            record = Mock(model="model", artifacts={"session": "session.jsonl"})
            messages = session_messages(root, record)
            self.assertEqual([(message.role, message.text) for message in messages],
                             [("system", "instructions"), ("user", "question"), ("assistant", "answer")])

    def test_capture_failure_preserves_record_and_events(self):
        def invoke(prompt, *, cwd, options, on_event):
            on_event({"type": "thread.started", "thread_id": "session"})
            return CodexResult(session_id="session", model="model", response_text="answer")

        def fail_capture(session_id, destination):
            raise OSError("session unavailable")

        with TemporaryDirectory() as directory:
            root = Path(directory)
            client = Mock(spec=CodexClient)
            client.run.side_effect = invoke
            with self.assertRaisesRegex(RuntimeError, "Could not capture"):
                record_codex(client, "question", cwd=root, directory=root / "record",
                             options=CodexRunOptions(), session_capture=fail_capture)
            record = CodexRecord.read(root / "record")
            self.assertEqual(record.output, "answer")
            self.assertEqual((root / "record" / record.artifacts["session_error"]).read_text(), "session unavailable")
            self.assertEqual(len(list(read_events(root / "record"))), 1)

    def test_record_and_reexport_preserve_partial_and_zero_scores(self):
        messages = [
            {"type": "item.completed", "item": {"type": "agent_message", "text": text}}
            for text in ("progress", "answer")
        ]

        def invoke(prompt, *, cwd, options, on_event):
            on_event({"type": "thread.started", "thread_id": "session"})
            for event in messages:
                on_event(event)
            return CodexResult(
                session_id="session", model="model", response_text="answer",
                input_tokens=12, cache_read_tokens=3, output_tokens=2,
            )

        with TemporaryDirectory() as directory:
            root = Path(directory)
            client = Mock(spec=CodexClient)
            client.run.side_effect = invoke
            record = record_codex(client, "question", cwd=root, directory=root / "record",
                                  options=CodexRunOptions())
            self.assertEqual(record.session_id, "session")
            self.assertGreaterEqual(record.elapsed_seconds, 0.0)
            self.assertEqual(list(read_events(root / "record")),
                             [{"type": "thread.started", "thread_id": "session"}, *messages])
            destination = root / "trial.eval"
            for scores in (None, {"reward": Score(value=0), "criteria": Score(value={"covered": 1})}):
                export_codex(root / "record", destination, task="external", trial_id="trial", scores=scores)
                log = read_eval_log(destination)
                sample, = log.samples
                self.assertEqual(sample.scores, scores)
                self.assertEqual(sample.output.completion, "answer")
                self.assertEqual(
                    [(message.role, message.text) for message in sample.messages],
                    [("user", "question"), ("assistant", "progress"), ("assistant", "answer")],
                )
                self.assertEqual(log.stats.model_usage["model"].input_tokens_cache_read, 3)

    def test_failure_preserves_stderr_and_reports_inspect_error(self):
        def invoke(prompt, *, cwd, options, on_event):
            on_event({"type": "thread.started", "thread_id": "session"})
            raise CodexInvocationError("failed", stderr="detail", returncode=2)

        with TemporaryDirectory() as directory:
            root = Path(directory)
            client = Mock(spec=CodexClient)
            client.run.side_effect = invoke
            with self.assertRaisesRegex(CodexInvocationError, "failed"):
                record_codex(client, "question", cwd=root, directory=root / "record",
                             options=CodexRunOptions())
            record = CodexRecord.read(root / "record")
            self.assertEqual(record.session_id, "session")
            self.assertEqual(record.error.returncode, 2)
            self.assertEqual((root / "record" / record.artifacts["stderr"]).read_text(), "detail")
            path = export_codex(root / "record", root / "trial.eval", task="external", trial_id="trial")
            log = read_eval_log(path)
            self.assertEqual(log.status, "error")
            self.assertEqual(log.error.message, "failed")
            self.assertIsNone(log.samples[0].scores)
