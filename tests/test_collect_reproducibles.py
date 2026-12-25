# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Tests of --collect-reproducibles against the real Hugging Face Hub, read as an
# anonymous caller. Heretic goes through every public repository tagged "heretic"
# and "reproducible", newest first. The test asks the Hub for the same listing and
# takes its newest repositories, up to one of each kind heretic must tell apart.
# One run collects into an archive in which the test stored the manifests of some
# of them beforehand, and is stopped once it has reported the last of them.
# Another collects into a new archive, and is stopped after its first download.
# Heretic's temporary files go to another filesystem than the archives, where a copy
# could not be renamed into them.

import hashlib
import re
import subprocess
import tempfile
import unittest
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from itertools import islice
from pathlib import Path

from heretic_cli import run_heretic, run_result, start_runs
from huggingface_hub import HfApi, scan_cache_dir
from huggingface_hub.hf_api import ModelInfo, RepoFile

MANIFEST = "reproduce/reproduce.json"

# The archive of each run, as given to heretic: the test stores files in the first
# one before heretic runs, the second doesn't exist yet.
ARCHIVES = {"collect": "../archive", "fresh": "archive"}

# The test looks at no more of the newest repositories than this. A run of this file
# makes about 1.5 API requests per repository looked at, which keeps it within the
# Hub's limit for anonymous callers, 500 requests per 5 minutes per IP address.
LIMIT = 200

# What the test stores in the archive before heretic runs.
STORED = "stored before this run\n"
OTHER_REVISION = "the manifest of another commit\n"
LEFTOVER = "a copy that was interrupted"
# The file outside the archive that a broken link in the archive points to.
LINKED = "linked.json"


@dataclass
class Repository:
    id: str
    # "quantized", "gated", "missing" (no manifest) or "found".
    kind: str
    # The commit at the head of the repository.
    head: str
    # The commit that last changed the manifest, and the Git object ID and size
    # of the manifest.
    commit: str = ""
    blob: str = ""
    size: int = 0

    @property
    def path(self) -> str:
        """Where the manifest is archived, relative to the archive."""

        return f"huggingface.co/{self.id}-{self.commit}.json"


def inspect(api: HfApi, model: ModelInfo) -> Repository:
    """
    Tells what kind of repository a model of the listing is, asking the Hub
    about its manifest if heretic has to.
    """

    assert model.sha is not None
    repository = Repository(model.id, "found", model.sha)

    if model.tags is not None and "gguf" in model.tags:
        repository.kind = "quantized"
    elif model.gated:
        # Gated repositories are never open to an anonymous caller.
        repository.kind = "gated"
    elif files := api.get_paths_info(model.id, MANIFEST, expand=True):
        assert isinstance(files[0], RepoFile) and files[0].last_commit is not None
        repository.commit = files[0].last_commit.oid
        repository.blob = files[0].blob_id
        repository.size = files[0].size
    else:
        repository.kind = "missing"

    return repository


def complete(window: list[Repository]) -> bool:
    """
    Says whether the newest repositories hold every kind heretic tells apart,
    with two found manifests that were last changed before the head of their
    repository, and two more, and end with one that heretic reports.
    """

    kinds = Counter(repository.kind for repository in window)
    changed_before_head = [
        repository
        for repository in window
        if repository.kind == "found" and repository.commit != repository.head
    ]

    return (
        kinds["quantized"] > 0
        and kinds["gated"] > 0
        and kinds["missing"] > 0
        and kinds["found"] >= 4
        and len(changed_before_head) >= 2
        and window[-1].kind in ("missing", "found")
    )


def newest_repositories() -> list[Repository]:
    """
    Returns the newest repositories of the listing that heretic goes through,
    up to the first point at which they are complete.
    """

    api = HfApi(token=False)
    models = islice(
        api.list_models(
            filter=["heretic", "reproducible"],
            sort="created_at",
            expand=["gated", "tags", "sha"],
        ),
        LIMIT,
    )
    window: list[Repository] = []

    with ThreadPoolExecutor(max_workers=8) as pool:
        while chunk := list(islice(models, 16)):
            for repository in pool.map(partial(inspect, api), chunk):
                window.append(repository)

                if complete(window):
                    return window

    raise AssertionError(
        f"the newest {len(window)} repositories of the Hub's listing of reproducible "
        "heretic models must hold, for this test, a quantization, a gated "
        "repository, one without a reproduce.json and four with one, two of which "
        f"were changed after it; the test looks at {LIMIT} at most"
    )


def git_blob_id(content: bytes) -> str:
    """Returns the ID that Git and the Hub give a file with this content."""

    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def collect(
    directory: Path, archive: str, last: Repository, lines: int, temporary: Path
) -> subprocess.CompletedProcess[str]:
    """
    Runs heretic --collect-reproducibles in a new directory, on the real Hub, with
    its temporary files in the given folder, and stops it once it has printed its
    line about the given repository, or the given number of lines, whichever comes
    first.
    """

    line = re.compile(rf"(?m)^{re.escape(last.id)}\.\.\.")

    return run_heretic(
        directory,
        ("--collect-reproducibles", archive),
        {},
        "",
        lambda output: line.search(output) is not None or output.count("\n") >= lines,
        300,
        environment={"TMPDIR": str(temporary)},
        hub=True,
    )


class CollectReproduciblesTests(unittest.TestCase):
    root: Path
    archive: Path
    window: list[Repository]
    downloaded: list[Repository]
    stored: list[Repository]
    first_found: Repository
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.archive = cls.root / "archive"
        # Linux keeps /dev/shm in memory, apart from every disk: a manifest that
        # heretic copied there could not be renamed into an archive.
        temporary = Path(
            cls.enterClassContext(tempfile.TemporaryDirectory(dir="/dev/shm"))
        )

        if temporary.stat().st_dev == cls.root.stat().st_dev:
            raise AssertionError(
                "the test needs heretic's temporary files on another filesystem than "
                f"the archives, and {temporary} is on the same one as {cls.root}"
            )

        cls.window = newest_repositories()
        found = [repository for repository in cls.window if repository.kind == "found"]
        cls.first_found = found[0]
        # Two manifests are downloaded, and the commit at the head of their
        # repository is another than the one that last changed them, which
        # tells a download at the head from one at that commit.
        cls.downloaded = [
            repository for repository in found if repository.commit != repository.head
        ][:2]
        cls.stored = [
            repository for repository in found if repository not in cls.downloaded
        ]
        first, second = cls.downloaded
        files = {repository.path: STORED for repository in cls.stored} | {
            # The first one has a manifest of another commit in the archive, the
            # second a folder left over from an interrupted copy.
            f"huggingface.co/{first.id}-{first.head}.json": OTHER_REVISION,
            f"huggingface.co/{second.id.split('/')[0]}/tmpleftover/manifest.tmp": LEFTOVER,
        }

        for name, content in files.items():
            (cls.archive / name).parent.mkdir(parents=True, exist_ok=True)
            (cls.archive / name).write_text(content, encoding="utf-8")

        # The second one also has a broken link at its name, to a file in a folder
        # outside the archive: it doesn't count as stored, and must be replaced.
        (cls.root / "elsewhere").mkdir()
        (cls.archive / second.path).symlink_to(cls.root / "elsewhere" / LINKED)
        # A run that goes wrong is stopped once it has printed ten lines more than
        # it should, rather than going through the whole listing: the banner and
        # the header take six lines.
        lines = 16 + sum(
            repository.kind in ("missing", "found") for repository in cls.window
        )

        cls.runs = start_runs(
            cls,
            {
                name: partial(collect, cls.root / name, archive, last, lines, temporary)
                for name, archive, last in (
                    ("collect", ARCHIVES["collect"], cls.window[-1]),
                    ("fresh", ARCHIVES["fresh"], cls.first_found),
                )
            },
        )

    def reported(self, rule: str, run: str = "collect") -> list[str]:
        """
        Returns the lines heretic printed after its header, from the first one about
        a repository that the test knows: repositories created since the test asked
        the Hub come first, and are left out.
        """

        output = run_result(self, self.runs[run], rule).stdout

        if "Traceback" in output:
            self.fail(f"{rule}, without crashing\n\n{output}")

        header = (
            "\nCollecting reproduce.json files from Hugging Face and storing them in "
            f"{ARCHIVES[run]}...\n\n"
        )
        self.assertIn(header, output, f"{rule}, after its header")
        lines = output.split(header, 1)[1].splitlines()
        known = {f"{repository.id}..." for repository in self.window}

        while lines and lines[0].split(" ", 1)[0] not in known:
            lines.pop(0)

        return lines

    def line_of(self, repository: Repository, rule: str) -> str | None:
        """Returns the line heretic printed about a repository, if any."""

        lines = [
            line
            for line in self.reported(rule)
            if line.startswith(f"{repository.id}...")
        ]
        self.assertLessEqual(len(lines), 1, f"{rule}, once")
        return lines[0] if lines else None

    def cached(self, run: str = "collect") -> dict[str, set[str]]:
        """Returns the commits of each repository that heretic downloaded from."""

        cache = self.root / run / "huggingface" / "hub"

        if not cache.exists():
            return {}

        return {
            repository.repo_id: {
                revision.commit_hash for revision in repository.revisions
            }
            for repository in scan_cache_dir(cache).repos
        }

    def test_transcript(self) -> None:
        status = {
            "missing": "no reproduce.json found",
            "found": "already stored",
        }
        expected = [
            f"{repository.id}... "
            + (
                "downloaded"
                if repository in self.downloaded
                else status[repository.kind]
            )
            for repository in self.window
            if repository.kind in status
        ]

        self.assertEqual(
            self.reported("collecting must work through the repositories newest first"),
            expected,
            "collecting must report each repository that is not skipped on one line, "
            "in the order of the listing, saying what it did",
        )

    def test_new_archive(self) -> None:
        rule = (
            "collecting into a folder that does not exist yet must create it, and "
            "store the first manifest there"
        )
        status = {"missing": "no reproduce.json found", "found": "downloaded"}
        end = self.window.index(self.first_found) + 1
        expected = [
            f"{repository.id}... {status[repository.kind]}"
            for repository in self.window[:end]
            if repository.kind in status
        ]

        self.assertEqual(self.reported(rule, "fresh"), expected, rule)
        path = self.root / "fresh" / "archive" / self.first_found.path
        self.assertTrue(path.is_file(), f"{rule}: {self.first_found.path}")
        content = path.read_bytes()
        self.assertEqual(
            (len(content), git_blob_id(content)),
            (self.first_found.size, self.first_found.blob),
            rule,
        )
        self.assertEqual(
            self.cached("fresh").get(self.first_found.id),
            {self.first_found.commit},
            f"{rule}, downloaded at the commit in its filename",
        )

    def test_quantized_repositories_are_skipped(self) -> None:
        rule = "a repository tagged gguf holds quantizations, and must be skipped"

        for repository in self.window:
            if repository.kind == "quantized":
                self.assertIsNone(self.line_of(repository, rule), rule)

    def test_gated_repositories_are_skipped(self) -> None:
        rule = "a gated repository that the caller may not access must be skipped"

        for repository in self.window:
            if repository.kind == "gated":
                self.assertIsNone(self.line_of(repository, rule), rule)

    def test_missing_manifest_is_reported(self) -> None:
        rule = "a repository without a reproduce.json must be reported as such"

        for repository in self.window:
            if repository.kind == "missing":
                self.assertEqual(
                    self.line_of(repository, rule),
                    f"{repository.id}... no reproduce.json found",
                    rule,
                )
                self.assertEqual(
                    list(self.archive.glob(f"huggingface.co/{repository.id}-*")),
                    [],
                    f"{rule}, and nothing stored for it",
                )

    def test_stored_manifest_is_not_downloaded_again(self) -> None:
        rule = "a manifest that the archive holds must not be downloaded again"

        for repository in self.stored:
            self.assertEqual(
                self.line_of(repository, rule),
                f"{repository.id}... already stored",
                rule,
            )
            self.assertEqual(
                (self.archive / repository.path).read_text(encoding="utf-8"),
                STORED,
                f"{rule}, nor overwritten",
            )

        self.assertEqual(
            self.cached().keys() & {repository.id for repository in self.stored},
            set(),
            f"{rule}, nor fetched",
        )

    def test_new_manifest_is_stored_under_its_commit(self) -> None:
        rule = (
            "a new manifest must be stored under the full hash of the commit that "
            "last changed it, with the content it has there"
        )

        for repository in self.downloaded:
            self.assertEqual(
                self.line_of(repository, rule), f"{repository.id}... downloaded", rule
            )
            path = self.archive / repository.path
            self.assertTrue(path.is_file(), f"{rule}: {repository.path}")
            content = path.read_bytes()
            self.assertEqual(
                (len(content), git_blob_id(content)),
                (repository.size, repository.blob),
                f"{rule}: {repository.path}",
            )

    def test_manifest_is_downloaded_at_its_commit(self) -> None:
        self.reported("collecting must download the manifests it stores")
        revisions = self.cached()

        for repository in self.downloaded:
            self.assertEqual(
                revisions.get(repository.id),
                {repository.commit},
                "a manifest must be downloaded at the commit in its filename, not "
                f"at the head of its repository: {repository.id}",
            )

    def test_manifest_of_another_commit_is_kept_and_not_taken_as_stored(self) -> None:
        rule = (
            "the manifest of another commit of a repository must neither count as "
            "the one to store nor be replaced"
        )
        repository = self.downloaded[0]

        self.assertEqual(
            self.line_of(repository, rule), f"{repository.id}... downloaded", rule
        )
        self.assertEqual(
            (
                self.archive
                / "huggingface.co"
                / f"{repository.id}-{repository.head}.json"
            ).read_text(encoding="utf-8"),
            OTHER_REVISION,
            rule,
        )

    def test_leftover_of_an_interrupted_copy_is_not_taken_as_stored(self) -> None:
        rule = "a folder left over from an interrupted copy must not count as stored"
        repository = self.downloaded[1]

        self.assertEqual(
            self.line_of(repository, rule), f"{repository.id}... downloaded", rule
        )
        self.assertTrue((self.archive / repository.path).is_file(), rule)

    def test_manifest_is_renamed_into_place_once_copied(self) -> None:
        # A copy made in heretic's temporary folder would end in a traceback: it
        # can't be renamed across filesystems.
        rule = (
            "a new manifest must be copied beside its name in the archive, then "
            "renamed to that name, replacing what is there, never written there in "
            "place"
        )
        repository = self.downloaded[1]

        self.assertEqual(
            self.line_of(repository, rule), f"{repository.id}... downloaded", rule
        )
        self.assertFalse(
            (self.archive / repository.path).is_symlink(),
            f"{rule}: the link at its name is still there",
        )
        self.assertEqual(
            list((self.root / "elsewhere").iterdir()),
            [],
            f"{rule}: it was written where the link at its name points",
        )

    def test_copies_leave_no_folders_behind(self) -> None:
        self.reported("collecting must end its copies")
        leftover = (
            self.archive
            / "huggingface.co"
            / self.downloaded[1].id.split("/")[0]
            / "tmpleftover"
        )

        self.assertEqual(
            [
                path
                for path in self.archive.glob("huggingface.co/*/*")
                if path.is_dir() and path != leftover
            ],
            [],
            "a copy into the archive must leave no folder behind",
        )


if __name__ == "__main__":
    unittest.main()
