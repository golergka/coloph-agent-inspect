"""Serve private Hugging Face bucket logs through Inspect View and a Space edge."""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

_VIEW_PORT = 7575
_SPACE_PORT = 7860
_SPACE_HOST = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.hf\.space")
_PATH_COMPONENT = r"[a-zA-Z0-9][a-zA-Z0-9_.-]*"
_BUCKET_PATH = re.compile(rf"hf://buckets/{_PATH_COMPONENT}/{_PATH_COMPONENT}(?:/{_PATH_COMPONENT})*")


def _nginx_config(host: str) -> str:
    # The private Space edge authenticates viewers. Only the loopback Inspect
    # process needs the bucket token. Keep edge credentials out of its requests.
    return f"""
worker_processes 1;
error_log stderr warn;
events {{ worker_connections 1024; }}
http {{
    access_log off;
    map $http_upgrade $connection_upgrade {{ default upgrade; '' close; }}
    server {{
        listen {_SPACE_PORT};
        server_name _;
        location / {{
            proxy_pass http://127.0.0.1:{_VIEW_PORT};
            proxy_http_version 1.1;
            proxy_set_header Host {host};
            proxy_set_header X-Forwarded-Proto https;
            proxy_set_header Authorization "";
            proxy_set_header Cookie "";
            proxy_set_header Upgrade $http_upgrade;
            proxy_set_header Connection $connection_upgrade;
            proxy_read_timeout 3600s;
            proxy_buffering off;
        }}
    }}
}}
"""


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _serve(host: str, log_dir: str) -> int:
    stop_requested = False

    def request_stop(_signal: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    with TemporaryDirectory(prefix="coloph-inspect-viewer-") as directory, ExitStack() as cleanup:
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous = signal.signal(signum, request_stop)
            cleanup.callback(signal.signal, signum, previous)

        nginx_config = Path(directory) / "nginx.conf"
        nginx_config.write_text(_nginx_config(host), encoding="utf-8")
        viewer = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "inspect_ai",
                "view",
                "--host",
                "127.0.0.1",
                "--port",
                str(_VIEW_PORT),
                "--trusted-origin",
                f"https://{host}",
                "--log-dir",
                log_dir,
                "--recursive",
                "--no-trust-content",
            ]
        )
        cleanup.callback(_stop, viewer)
        nginx_environment = os.environ.copy()
        nginx_environment.pop("HF_TOKEN", None)
        nginx = subprocess.Popen(["nginx", "-c", str(nginx_config), "-g", "daemon off;"], env=nginx_environment)
        cleanup.callback(_stop, nginx)

        while not stop_requested:
            for process in (viewer, nginx):
                status = process.poll()
                if status is not None:
                    return 128 - status if status < 0 else status or 1
            time.sleep(1)
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the viewer in a private Space with a read token for the bucket."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-dir", default=os.getenv("INSPECT_LOG_DIR", ""), help="Hugging Face bucket path.")
    log_dir = parser.parse_args(argv).log_dir.rstrip("/")
    host = os.getenv("SPACE_HOST", "")
    if not _SPACE_HOST.fullmatch(host):
        parser.error("SPACE_HOST must be the assigned .hf.space hostname.")
    if not _BUCKET_PATH.fullmatch(log_dir):
        parser.error("Set --log-dir or INSPECT_LOG_DIR to an hf://buckets/owner/bucket path.")
    if not os.getenv("HF_TOKEN", "").strip():
        parser.error("Set HF_TOKEN to a token with read access to the private bucket.")
    return _serve(host, log_dir)


if __name__ == "__main__":
    raise SystemExit(main())
