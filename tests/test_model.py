"""Exercise the installed Codex provider through the standard Inspect CLI."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from inspect_ai.log import read_eval_log


class ExternalCodexModelTest(unittest.TestCase):
    def test_inspect_resolves_the_installed_provider_without_a_launcher(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            task = root / "task.py"
            task.write_text(
                "from inspect_ai import Task, task\n"
                "from inspect_ai.dataset import Sample\n"
                "from inspect_ai.solver import solver\n"
                "@solver\n"
                "def external():\n"
                "    async def solve(state, generate):\n"
                "        return state\n"
                "    return solve\n"
                "@task\n"
                "def example():\n"
                "    return Task(dataset=[Sample(input='Hello')], solver=external())\n",
                encoding="utf-8",
            )
            logs = root / "logs"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "inspect_ai",
                    "eval",
                    str(task),
                    "--model",
                    "codex/example-model",
                    "--log-dir",
                    str(logs),
                    "--display",
                    "none",
                ],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            )
            log = read_eval_log(next(logs.glob("*.eval")), header_only=True)
            self.assertEqual(log.status, "success")
            self.assertEqual(log.eval.model, "codex/example-model")


if __name__ == "__main__":
    unittest.main()
