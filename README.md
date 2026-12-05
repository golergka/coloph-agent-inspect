# Coloph Agent Inspect

Use this library to understand how a coding agent got its benchmark score.
It gives you the same way to inspect runs across benchmarks.

The library connects Coloph Agent Runtime to Inspect AI. It records the agent
configuration, session, output, events, errors, timing and token usage.
Your benchmark supplies the tasks and scores.

## Install

Requires Python 3.11 or later.

```sh
uv add "coloph-agent-inspect[codex]"
```

Add the `publish` extra to publish Inspect logs to Hugging Face.

## Inspect runs the benchmark

Pass `codex_solver` the workspace and the directory for trial records. Use your
benchmark's dataset and scorer. With multiple samples, provide a workspace
function that returns a separate checkout or container path for each sample.

```python
from pathlib import Path

from inspect_ai import Task
from coloph_agent_inspect.codex import codex_solver

task = Task(
    dataset=dataset,
    solver=codex_solver(cwd=Path("/workspace"), records=Path("agent-runs")),
    scorer=benchmark_scorer,
)
```

The default client runs Codex locally. To use a container that Coloph
already created, pass the container's Codex client with `client=`.
Custom clients can implement the public `coloph_agent_inspect.CodexRunner` protocol.

Set `CODEX_MODEL` to the model name. Run your task with the native Inspect CLI.

```sh
inspect eval benchmark.py --model "codex/$CODEX_MODEL"
```

The `codex/` provider supplies the model name in Inspect. The solver sends the task to Codex.

## Another tool runs the benchmark

Call `record_codex` where your existing runner invokes Coloph.

```python
from pathlib import Path

from coloph_agent_inspect.recording import record_codex

record = record_codex(
    client, prompt, cwd=Path("/workspace"),
    directory=Path("agent-runs/trial-1"), options=options,
)
```

After the benchmark produces scores, add them to the Inspect log.

```sh
coloph-agent-inspect agent-runs/trial-1 logs/trial-1.eval --task my-benchmark --scores scores.json
inspect view --log-dir logs
```

The scores file maps metric names to values, for example `{"passed": 1}`.
Omit that file to inspect an ungraded run. Use a separate directory for each
agent invocation. Pass `session_directory` to preserve the files from an
isolated session directory.

For a remote session, pass `session_capture` a callback that copies the original
session file to the supplied destination. The recorded event stream includes
observed timestamps when the client provides them. Inspect shows reasoning text
only when Codex exposes it; encrypted reasoning cannot be displayed as text.
Session files can contain sensitive data. Store them with appropriate access.

The logs contain benchmark prompts and agent output. Store them with the same
access controls as the source data. Full model requests and responses require a
capture that supplies them. The Codex event stream supplies agent messages and
recorded tool events.

## Publish logs to a Hugging Face Space

Install the publication extra.

```sh
uv add 'coloph-agent-inspect[publish]'
```

Pass the completed log and the ID of a public Static HTML Space. The function returns the run URL.
It updates the Space index to include the published run.

```python
from pathlib import Path

from huggingface_hub import HfApi

from coloph_agent_inspect.publishing import publish_static_space

url = publish_static_space(Path("logs/trial-1.eval"), HfApi(), "my-team/my-space")
```

Use `stage` to attach files or update the log copy before publication. The callback receives the log
and `PublicationArtifacts`. Its `add()` method returns the public URL of each attachment. Use
`customize_viewer` to add viewer files after Inspect builds the run viewer and the Space index.
Set `variant` when publishing different bundles from the same input log.

The original Codex session stays local by default. Call `stage_codex_session` from `stage` to attach
it. Review the session and log before publishing them to a public Space.

For live logs written to a Hugging Face bucket, call `download_live_logs(remote_dir, log_dir,
token=token)`. It copies direct child `.eval` and `.json` logs and leaves any existing local file in
place.

## View active runs privately

Use a private Hugging Face Docker Space with port `7860`. Its edge authenticates browser requests
before nginx forwards them to Inspect View on loopback. Keep the Space private.

Install nginx and `coloph-agent-inspect[publish]` in the Space image. Add `HF_TOKEN` as a Space
secret with read access to the private log bucket. Hugging Face supplies `SPACE_HOST` at startup.
Set `INSPECT_LOG_DIR` to the bucket path, such as `hf://buckets/my-team/private-logs`.

Run this command as the Space entry point.

```sh
python -m coloph_agent_inspect.live_viewer
```

Pass `--log-dir` to select a different bucket path. The viewer lists logs recursively and shows log
content as plain text.
