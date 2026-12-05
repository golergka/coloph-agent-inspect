"""Publish Inspect viewer bundles and retrieve live logs from Hugging Face."""

from __future__ import annotations

import hashlib
import re
import shutil
from collections.abc import Callable, Iterator
from importlib.resources import files
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from urllib.parse import quote

from inspect_ai.event import InfoEvent
from inspect_ai.log import EvalLog, EvalSample, bundle_log_dir, read_eval_log
from inspect_ai.scorer import Score

from .export import write_log

if TYPE_CHECKING:
    from huggingface_hub import HfApi

_RUN_LOG = re.compile(r"runs/([0-9a-f]{64})/logs/run\.(eval|json)")
_TRIAL_DIRECTORY = re.compile(r"trial-[a-zA-Z0-9_-]+")
_SPACE_VIEWER_SCRIPT = "coloph-space-viewer.js"


class PublicationArtifacts:
    """Stage caller-selected artifacts and build their public URLs."""

    def __init__(self, directory: Path, base_url: str) -> None:
        self._directory = directory
        self._base_url = base_url.rstrip("/")

    def add(self, source: Path, destination: str | PurePosixPath) -> str:
        """Copy a file or directory to a unique bundle path and return its URL."""
        target = PurePosixPath(destination)
        if (
            target.is_absolute()
            or not target.parts
            or any(part.startswith(".") or "\\" in part for part in target.parts)
        ):
            raise ValueError(f"Invalid publication artifact path: {destination}")

        entries = [source, *source.rglob("*")] if source.is_dir() else [source]
        for entry in entries:
            if entry.is_symlink():
                raise ValueError(f"Refusing to publish a symlink: {entry}")
            if not (entry.is_file() or entry.is_dir()):
                raise ValueError(f"Expected a regular publication file or directory: {entry}")

        output = self._directory.joinpath(*target.parts)
        if output.exists():
            raise FileExistsError(f"Publication artifact already exists: {destination}")
        output.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, output)
        else:
            shutil.copyfile(source, output)
        relative_url = "/".join(quote(part, safe="") for part in target.parts)
        return f"{self._base_url}/{relative_url}"


StagePublication = Callable[[EvalLog, PublicationArtifacts], None]
CustomizeViewer = Callable[[Path], None]


def _sample_scores(sample: EvalSample) -> Iterator[Score]:
    yield from (sample.scores or {}).values()
    yield from (event.score for event in sample.events or [] if event.event == "score")


def replace_score_link(sample: EvalSample, previous_url: str, published_url: str) -> None:
    """Replace an artifact URL in sample and timeline score explanations."""
    for score in _sample_scores(sample):
        if score.explanation:
            score.explanation = score.explanation.replace(previous_url, published_url)


def stage_codex_session(
    sample: EvalSample,
    records: Path,
    artifacts: PublicationArtifacts,
) -> str | None:
    """Attach the raw session recorded by codex_solver, when explicitly requested."""
    recorded_artifacts = sample.metadata.get("artifacts", {})
    if not isinstance(recorded_artifacts, dict) or "session" not in recorded_artifacts:
        return None

    directory = sample.metadata.get("record_directory")
    if (
        not isinstance(directory, str)
        or not _TRIAL_DIRECTORY.fullmatch(directory)
        or recorded_artifacts["session"] != "session.jsonl"
    ):
        raise ValueError(f"Invalid Codex session record for {sample.id}")

    record_dir = records / directory
    source = record_dir / "session.jsonl"
    if record_dir.is_symlink() or source.is_symlink():
        raise ValueError(f"Refusing to publish an unsafe Codex session file for {sample.id}: {directory}")
    if not source.is_file():
        raise ValueError(f"Missing Codex session file for {sample.id}: {directory}")

    url = artifacts.add(source, f"sessions/{directory}/session.jsonl")
    sample.metadata["codex_session_url"] = url
    link = f"[Download original Codex session]({url})"
    for score in _sample_scores(sample):
        if link not in (score.explanation or ""):
            score.explanation = ((score.explanation or "").rstrip() + "\n\n" + link).lstrip()
    if sample.events is None:
        sample.events = []
    sample.events.append(InfoEvent(source="Codex session", data=link))
    return url


def static_space_origin(api: HfApi, space_id: str) -> str:
    """Return the public origin of a static Space that can host the viewer."""
    space = api.space_info(space_id)
    if space.sdk != "static" or space.private or not space.host:
        raise ValueError(f"Use a public Hugging Face Static HTML Space for {space_id}.")
    return space.host.rstrip("/")


def download_live_logs(remote_dir: str, log_dir: Path, *, token: str) -> None:
    """Copy direct child Inspect logs from Hugging Face without overwriting local files."""
    from huggingface_hub import HfFileSystem

    remote_dir = remote_dir.rstrip("/")
    remote_root = remote_dir.removeprefix("hf://")
    filesystem = HfFileSystem(token=token)
    log_dir.mkdir(parents=True, exist_ok=True)
    for remote in filesystem.glob(f"{remote_dir}/*"):
        parent, _, name = remote.removeprefix("hf://").rpartition("/")
        if (
            parent != remote_root
            or not name.endswith((".eval", ".json"))
            or name.startswith(".")
            or "\\" in name
            or not name.isprintable()
            or filesystem.isdir(remote)
        ):
            continue
        target = log_dir / name
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Refusing to overwrite {target}.")
        with TemporaryDirectory(dir=log_dir) as temporary:
            staging = Path(temporary) / name
            filesystem.get_file(remote, str(staging))
            target.hardlink_to(staging)


def publication_id(log: Path, *, variant: str | None = None) -> str:
    """Content-address the input log and separate optional publication variants."""
    with log.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256")
    if variant:
        digest.update(b"\0" + variant.encode("utf-8"))
    return digest.hexdigest()


def _bundle_viewer(logs: Path, viewer: Path) -> None:
    bundle_log_dir(log_dir=str(logs), output_dir=str(viewer))
    index = viewer / "index.html"
    html = index.read_text(encoding="utf-8")
    for directive in ("font-src", "connect-src"):
        html = html.replace(f"{directive} 'self';", f"{directive} 'self' https://*.cdn.hf.co;", 1)
    (viewer / _SPACE_VIEWER_SCRIPT).write_bytes(
        files("coloph_agent_inspect").joinpath("assets", _SPACE_VIEWER_SCRIPT).read_bytes()
    )
    index.write_text(
        html.replace("</head>", f'<script src="./{_SPACE_VIEWER_SCRIPT}"></script>\n</head>', 1),
        encoding="utf-8",
    )


def refresh_static_space(
    api: HfApi,
    space_id: str,
    *,
    customize_viewer: CustomizeViewer | None = None,
) -> None:
    """Rebuild the Space index from all published runs at one repository revision."""
    from huggingface_hub import CommitOperationAdd
    from huggingface_hub.errors import HfHubHTTPError

    static_space_origin(api, space_id)
    for attempt in range(3):
        revision = api.space_info(space_id).sha
        paths = api.list_repo_files(space_id, repo_type="space", revision=revision)
        runs = {
            match.group(1): match.group(0)
            for path in sorted(paths, reverse=True)
            if (match := _RUN_LOG.fullmatch(path))
        }
        if not runs:
            raise ValueError("The Space has no published runs to index.")

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            logs = root / "logs"
            logs.mkdir()
            for run_id, path in sorted(runs.items()):
                destination = logs / f"{run_id}.eval"
                downloaded = api.hf_hub_download(space_id, path, repo_type="space", revision=revision)
                if path.endswith(".eval"):
                    shutil.copyfile(downloaded, destination)
                else:
                    write_log(read_eval_log(downloaded, resolve_attachments=True), destination)

            viewer = root / "viewer"
            _bundle_viewer(logs, viewer)
            if customize_viewer is not None:
                customize_viewer(viewer)
            operations = [
                CommitOperationAdd(
                    path_in_repo=path.relative_to(viewer).as_posix(),
                    path_or_fileobj=str(path),
                )
                for path in sorted(viewer.rglob("*"))
                if path.is_file()
            ]
            try:
                api.create_commit(
                    repo_id=space_id,
                    repo_type="space",
                    operations=operations,
                    commit_message="Update Inspect run index",
                    parent_commit=revision,
                )
                return
            except HfHubHTTPError as error:
                if getattr(error.response, "status_code", None) not in (409, 412) or attempt == 2:
                    raise


def publish_static_space(
    log: Path,
    api: HfApi,
    space_id: str,
    *,
    stage: StagePublication | None = None,
    customize_viewer: CustomizeViewer | None = None,
    variant: str | None = None,
) -> str:
    """Publish a finished log, optionally staging artifacts and customizing its viewer."""
    header = read_eval_log(log, header_only=True)
    if header.status == "started":
        raise ValueError("Wait for the Inspect run to finish before you publish it.")

    origin = static_space_origin(api, space_id)
    run_id = publication_id(log, variant=variant)
    destination = f"runs/{run_id}"
    base_url = f"{origin}/{destination}"

    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        logs = root / "logs"
        logs.mkdir()
        snapshot = logs / "run.eval"
        record = read_eval_log(log, resolve_attachments=True)
        staged = root / "artifacts"
        if stage is not None:
            stage(record, PublicationArtifacts(staged, base_url))
        write_log(record, snapshot)

        viewer = root / "viewer"
        _bundle_viewer(logs, viewer)
        if not (viewer / "logs" / snapshot.name).is_file():
            raise ValueError(f"Inspect did not include {log.name} in the viewer bundle.")

        if staged.is_dir():
            for source in sorted(staged.iterdir()):
                target = viewer / source.name
                if target.exists():
                    raise ValueError(f"Publication artifact conflicts with the viewer: {source.name}")
                source.rename(target)
        if customize_viewer is not None:
            customize_viewer(viewer)
        api.upload_folder(
            repo_id=space_id,
            repo_type="space",
            folder_path=viewer,
            path_in_repo=destination,
            commit_message=f"Publish Inspect run {run_id[:12]}",
        )

    refresh_static_space(api, space_id, customize_viewer=customize_viewer)
    return f"{base_url}/index.html"
