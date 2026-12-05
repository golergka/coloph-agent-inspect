"""Check private viewer configuration and cleanup without starting services."""

import io
import signal
import subprocess
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest.mock import Mock, patch

from coloph_agent_inspect import live_viewer

HOST = "my-team-my-viewer.hf.space"
BUCKET = "hf://buckets/my-team/private-logs"
ENVIRONMENT = {"SPACE_HOST": HOST, "HF_TOKEN": "private-bucket-read-token", "INSPECT_LOG_DIR": BUCKET}


class LiveViewerTest(unittest.TestCase):
    def test_viewer_uses_private_bucket_and_terminates_proxy_when_it_exits(self):
        viewer = Mock(poll=Mock(return_value=2))
        nginx = Mock(poll=Mock(return_value=None))

        def start(command, **kwargs):
            if command[0] == sys.executable:
                self.assertEqual(command[1:4], ["-m", "inspect_ai", "view"])
                self.assertEqual(command[command.index("--host") + 1], "127.0.0.1")
                self.assertEqual(command[command.index("--trusted-origin") + 1], f"https://{HOST}")
                self.assertEqual(command[command.index("--log-dir") + 1], f"{BUCKET}/trial")
                self.assertIn("--no-trust-content", command)
                self.assertIn("--recursive", command)
                self.assertNotIn(ENVIRONMENT["HF_TOKEN"], command)
                self.assertNotIn("env", kwargs)
                return viewer

            self.assertEqual(command[0], "nginx")
            self.assertNotIn("HF_TOKEN", kwargs["env"])
            config = Path(command[2]).read_text(encoding="utf-8")
            self.assertIn("listen 7860;", config)
            self.assertIn("proxy_pass http://127.0.0.1:7575;", config)
            self.assertIn(f"proxy_set_header Host {HOST};", config)
            self.assertIn('proxy_set_header Authorization "";', config)
            self.assertIn('proxy_set_header Cookie "";', config)
            self.assertNotIn(ENVIRONMENT["HF_TOKEN"], config)
            return nginx

        with patch.dict("os.environ", ENVIRONMENT, clear=True), patch("subprocess.Popen", side_effect=start):
            self.assertEqual(live_viewer.main(["--log-dir", f"{BUCKET}/trial/"]), 2)
        viewer.terminate.assert_not_called()
        nginx.terminate.assert_called_once_with()
        nginx.wait.assert_called_once_with(timeout=10)

    def test_terminates_viewer_if_nginx_fails_to_start(self):
        viewer = Mock(poll=Mock(return_value=None))
        with (
            patch.dict("os.environ", ENVIRONMENT, clear=True),
            patch("subprocess.Popen", side_effect=[viewer, FileNotFoundError("nginx")]) as start,
            self.assertRaises(FileNotFoundError),
        ):
            live_viewer.main([])
        self.assertEqual(start.call_args_list[0].args[0][-3], BUCKET)
        viewer.terminate.assert_called_once_with()

    def test_signal_stops_both_processes_and_kills_an_unresponsive_child(self):
        viewer = Mock(poll=Mock(return_value=None))
        nginx = Mock(poll=Mock(return_value=None))
        nginx.wait.side_effect = [subprocess.TimeoutExpired("nginx", 10), 0]
        previous = signal.getsignal(signal.SIGTERM)

        def signal_stop(_delay):
            handler = signal.getsignal(signal.SIGTERM)
            self.assertNotEqual(previous, handler)
            handler(signal.SIGTERM, None)

        with (
            patch.dict("os.environ", ENVIRONMENT, clear=True),
            patch("subprocess.Popen", side_effect=[viewer, nginx]),
            patch("time.sleep", side_effect=signal_stop),
        ):
            self.assertEqual(live_viewer.main([]), 0)
        self.assertEqual(signal.getsignal(signal.SIGTERM), previous)
        viewer.terminate.assert_called_once_with()
        nginx.terminate.assert_called_once_with()
        nginx.kill.assert_called_once_with()

    def test_invalid_settings_fail_without_starting_services_or_printing_secret(self):
        cases = [
            ("SPACE_HOST", "", "SPACE_HOST"),
            ("SPACE_HOST", "my-team.hf.space; malicious", "SPACE_HOST"),
            ("INSPECT_LOG_DIR", "https://example.test/", "INSPECT_LOG_DIR"),
            ("INSPECT_LOG_DIR", "hf://buckets/my-team/private-logs/../other", "INSPECT_LOG_DIR"),
            ("HF_TOKEN", " ", "HF_TOKEN"),
        ]
        for variable, invalid_value, message in cases:
            output = io.StringIO()
            with (
                self.subTest(variable=variable, invalid_value=invalid_value),
                patch.dict("os.environ", {**ENVIRONMENT, variable: invalid_value}, clear=True),
                patch("subprocess.Popen") as start,
                redirect_stderr(output),
                self.assertRaises(SystemExit) as exit_info,
            ):
                live_viewer.main([])
            self.assertEqual(exit_info.exception.code, 2)
            self.assertIn(message, output.getvalue())
            self.assertNotIn(ENVIRONMENT["HF_TOKEN"], output.getvalue())
            start.assert_not_called()
