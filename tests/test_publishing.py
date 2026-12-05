"""Exercise static Space publication without uploading benchmark data."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from huggingface_hub.errors import HfHubHTTPError
from inspect_ai.log import EvalSample, read_eval_log, write_eval_log
from inspect_ai.model import ModelOutput
from inspect_ai.scorer import Score

from coloph_agent_inspect.export import export_trial, write_log
from coloph_agent_inspect.publishing import (
    PublicationArtifacts,
    download_live_logs,
    publication_id,
    publish_static_space,
    refresh_static_space,
    replace_score_link,
    stage_codex_session,
)

ORIGIN = "https://test-coloph.hf.space"
SPACE_ID = "my-team/test-coloph"
BUCKET = "hf://buckets/my-team/test-coloph/logs"


class LiveLogDownloadTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.destination = Path(temporary.name) / "logs"

    def test_downloads_only_direct_logs(self):
        paths = [
            "new.eval",
            "old.json",
            "directory.eval",
            "nested/child.eval",
            "notes.txt",
            ".hidden.eval",
            "invalid\\name.eval",
        ]
        remotes = [f"{BUCKET.removeprefix('hf://')}/{path}" for path in paths]
        remotes.append("buckets/another-team/another-bucket/logs/foreign.eval")

        def download(remote, destination):
            Path(destination).write_bytes(remote.rsplit("/", 1)[-1].encode())

        filesystem = SimpleNamespace(
            glob=lambda _: remotes,
            isdir=lambda path: path.endswith("/directory.eval"),
            get_file=download,
        )
        with patch("huggingface_hub.HfFileSystem", return_value=filesystem) as constructor:
            download_live_logs(f"{BUCKET}/", self.destination, token="private-token")
        constructor.assert_called_once_with(token="private-token")
        self.assertEqual(
            {path.name: path.read_bytes() for path in self.destination.iterdir()},
            {"new.eval": b"new.eval", "old.json": b"old.json"},
        )

    def test_discards_a_partial_download(self):
        def download(remote, destination):
            Path(destination).write_bytes(b"partial")
            raise OSError("download interrupted")

        filesystem = SimpleNamespace(glob=lambda _: [f"{BUCKET}/run.eval"], isdir=lambda _: False, get_file=download)
        with patch("huggingface_hub.HfFileSystem", return_value=filesystem), self.assertRaises(OSError):
            download_live_logs(BUCKET, self.destination, token="private-token")
        self.assertEqual(list(self.destination.iterdir()), [])

    def test_never_overwrites_a_log_written_during_download(self):
        target = self.destination / "run.eval"

        def download(remote, destination):
            Path(destination).write_bytes(b"download")
            target.write_bytes(b"concurrent write")

        filesystem = SimpleNamespace(glob=lambda _: [f"{BUCKET}/run.eval"], isdir=lambda _: False, get_file=download)
        with patch("huggingface_hub.HfFileSystem", return_value=filesystem), self.assertRaises(FileExistsError):
            download_live_logs(BUCKET, self.destination, token="private-token")
        self.assertEqual(list(self.destination.iterdir()), [target])
        self.assertEqual(target.read_bytes(), b"concurrent write")


class RecordingSpace:
    """Keep uploaded paths in memory and let tests simulate a revision conflict."""

    def __init__(self, cache: Path):
        self.cache = cache
        self.files: dict[str, bytes] = {}
        self.commits: list[str] = []
        self.revision = "r1"
        self.conflict = False

    def space_info(self, space_id):
        return SimpleNamespace(sdk="static", private=False, host=ORIGIN, sha=self.revision)

    def upload_folder(self, *, folder_path, path_in_repo, **options):
        for path in folder_path.rglob("*"):
            if path.is_file():
                self.files[f"{path_in_repo}/{path.relative_to(folder_path).as_posix()}"] = path.read_bytes()

    def list_repo_files(self, space_id, *, revision, **options):
        return list(self.files)

    def hf_hub_download(self, space_id, path, **options):
        cached = self.cache / path
        cached.parent.mkdir(parents=True, exist_ok=True)
        cached.write_bytes(self.files[path])
        return cached

    def create_commit(self, *, operations, parent_commit, **options):
        self.commits.append(parent_commit)
        if self.conflict:
            self.conflict = False
            self.revision = "r2"
            request = httpx.Request("POST", f"{ORIGIN}/")
            raise HfHubHTTPError("revision conflict", response=httpx.Response(409, request=request))
        for operation in operations:
            self.files[operation.path_in_repo] = Path(operation.path_or_fileobj).read_bytes()


class StaticSpacePublishingTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.api = RecordingSpace(self.root / "download-cache")
        self.log = export_trial(
            self.root / "submission.eval",
            task="example",
            trial_id="trial-example",
            prompt="Implement the app",
            output=ModelOutput(model="codex/example-model", completion="Done"),
            scores={"result": Score(value=1, explanation="Preview at http://localhost/preview")},
        )

    def test_publish_normalizes_the_log_stages_files_and_customizes_both_viewers(self):
        source = self.root / "external-preview.html"
        source.write_text("<h1>Sample app</h1>", encoding="utf-8")
        legacy = self.root / "submission.json"
        write_eval_log(read_eval_log(self.log), legacy, format="json")

        def stage(record, artifacts):
            self.assertEqual(record.samples[0].id, "trial-example")
            link = artifacts.add(source, "apps/sample app.html")
            replace_score_link(record.samples[0], "http://localhost/preview", link)

        def customize(viewer):
            (viewer / "sample-labels.json").write_text('["example"]', encoding="utf-8")

        run = f"runs/{publication_id(legacy)}"
        url = publish_static_space(legacy, self.api, SPACE_ID, stage=stage, customize_viewer=customize)
        self.assertEqual(url, f"{ORIGIN}/{run}/index.html")
        self.assertEqual(self.api.files[f"{run}/apps/sample app.html"], source.read_bytes())
        self.assertIn(f"{run}/sample-labels.json", self.api.files)
        self.assertEqual(self.api.files["sample-labels.json"], b'["example"]')
        self.assertIn(f"logs/{publication_id(legacy)}.eval", self.api.files)
        page = self.api.files[f"{run}/index.html"].decode("utf-8")
        self.assertIn('src="./coloph-space-viewer.js"', page)
        self.assertIn("connect-src 'self' https://*.cdn.hf.co;", page)

        uploaded = self.api.hf_hub_download(SPACE_ID, f"{run}/logs/run.eval")
        self.assertIn(
            f"{ORIGIN}/{run}/apps/sample%20app.html",
            read_eval_log(uploaded).samples[0].scores["result"].explanation,
        )

    def test_retry_rebuilds_against_latest_revision_and_reads_legacy_runs(self):
        legacy = self.root / "existing.json"
        write_eval_log(read_eval_log(self.log), legacy, format="json")
        run_id = publication_id(legacy)
        self.api.files[f"runs/{run_id}/logs/run.json"] = legacy.read_bytes()
        self.api.conflict = True

        refresh_static_space(self.api, SPACE_ID)

        self.assertEqual(self.api.commits, ["r1", "r2"])
        self.assertIn(f"logs/{run_id}.eval", self.api.files)

    def test_variant_reserves_a_different_url(self):
        url = publish_static_space(self.log, self.api, SPACE_ID, variant="exclude-codex-sessions")
        alternate_id = publication_id(self.log, variant="exclude-codex-sessions")
        self.assertNotEqual(alternate_id, publication_id(self.log))
        self.assertEqual(url, f"{ORIGIN}/runs/{alternate_id}/index.html")

    def test_unfinished_run_cannot_be_uploaded(self):
        unfinished = read_eval_log(self.log)
        unfinished.status = "started"
        write_log(unfinished, self.log)
        with self.assertRaisesRegex(ValueError, "finish"):
            publish_static_space(self.log, self.api, SPACE_ID)
        self.assertEqual(self.api.files, {})

    def test_unsafe_artifact_links_are_rejected(self):
        artifacts = PublicationArtifacts(self.root / "stage", ORIGIN)
        source = self.root / "app"
        source.mkdir()
        (source / "outside").symlink_to(self.log)
        with self.assertRaisesRegex(ValueError, "symlink"):
            artifacts.add(source, "apps")
        with self.assertRaisesRegex(ValueError, "Invalid publication artifact path"):
            artifacts.add(self.log, "../logs")

    def test_codex_session_stays_with_its_record(self):
        records = self.root / "records"
        original = records / "trial-first"
        original.mkdir(parents=True)
        transcript = original / "session.jsonl"
        transcript.write_text('{"type":"session_meta"}\n', encoding="utf-8")
        sample = EvalSample(
            id=1,
            epoch=1,
            input="hello",
            target="",
            metadata={"artifacts": {"session": "session.jsonl"}, "record_directory": original.name},
            scores={"result": Score(value=1)},
        )
        output = self.root / "stage"
        artifacts = PublicationArtifacts(output, ORIGIN)

        url = stage_codex_session(sample, records, artifacts)

        self.assertEqual(url, f"{ORIGIN}/sessions/trial-first/session.jsonl")
        self.assertEqual((output / "sessions/trial-first/session.jsonl").read_bytes(), transcript.read_bytes())
        self.assertIn(url, sample.scores["result"].explanation)
        self.assertEqual(sample.events[-1].source, "Codex session")

        sibling = records / "trial-second"
        sibling.symlink_to(original, target_is_directory=True)
        sample.metadata["record_directory"] = sibling.name
        with self.assertRaisesRegex(ValueError, "unsafe Codex session"):
            stage_codex_session(sample, records, artifacts)


if __name__ == "__main__":
    unittest.main()
