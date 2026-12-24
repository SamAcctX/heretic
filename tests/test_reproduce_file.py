# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import copy
import hashlib
import json
import re
import socket
import subprocess
import tempfile
import threading
import tomllib
import unittest
from concurrent.futures import Future
from dataclasses import asdict
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError

from heretic_cli import check_run, run_heretic, start_runs
from optuna.trial import create_trial
from tiny_model import write_tiny_model

from heretic.config import InitOnlySettings
from heretic.errors import HereticError
from heretic.modifiers.abliteration import Parameters, WeightDistribution
from heretic.reproduce import load_reproduction_information
from heretic.scorer import Score
from heretic.utils import generate_reproduce_json

# Parameters of the abliteration modifier for the tiny model, and the scores,
# as a trial of a real run has them in its user attributes.
PARAMETERS = Parameters(
    direction_index=0.5,
    weight_distributions={
        component: WeightDistribution(
            max_weight=1.0,
            max_weight_position=1.0,
            min_weight=0.5,
            min_weight_distance=1.0,
        )
        for component in ("attn.o_proj", "mlp.down_proj")
    },
).to_dict()

SCORES = [
    {
        "name": name,
        "score": asdict(Score(value, f"{value}", f"{value}")),
        "baseline": asdict(Score(0.0, "0.0", "0.0")),
    }
    for name, value in (("KLDivergence", 0.25), ("KeywordRate", 0.5))
]

# Every field of a version 4 file that Heretic reads, by its location.
REQUIRED_FIELDS = [
    "version",
    "environment",
    "environment.heretic",
    "environment.heretic.version",
    "environment.heretic.metadata",
    "environment.pytorch_version",
    "environment.requirements",
    "settings",
    "parameters",
    "scores",
    "scores.1.name",
    "scores.1.score",
    "scores.1.score.md_display",
    "scores.1.baseline",
    "scores.1.baseline.md_display",
    "hashes",
]

# Fields with a value of the wrong type, and what is wrong with it.
STRING = "Input should be a valid string"
DICTIONARY = "Input should be a valid dictionary"
INVALID_FIELDS: list[tuple[str, Any, str]] = [
    ("version", 4, "Input should be '4'"),
    ("version", None, "Input should be '4'"),
    (
        "environment",
        [],
        "Input should be a valid dictionary or instance of EnvironmentInformation",
    ),
    (
        "environment.heretic",
        "1.0",
        "Input should be a valid dictionary or instance of HereticVersionInformation",
    ),
    ("environment.heretic.version", 1, STRING),
    ("environment.heretic.metadata", "pypi", DICTIONARY),
    ("environment.pytorch_version", None, STRING),
    ("environment.requirements", [], DICTIONARY),
    ("environment.requirements.torch", 2, STRING),
    ("settings", [], DICTIONARY),
    ("settings", "model", DICTIONARY),
    ("parameters", [], DICTIONARY),
    ("scores", {}, "Input should be a valid list"),
    (
        "scores.1",
        "KeywordRate",
        "Input should be a valid dictionary or instance of ScoreRecord",
    ),
    ("scores.1.name", 1, STRING),
    ("scores.1.score.md_display", 0.5, STRING),
    ("scores.1.baseline.md_display", None, STRING),
    ("hashes", [], DICTIONARY),
    ("hashes.model", 1, STRING),
]

# The metadata of the installation of Heretic: refused, with the reason,
# and accepted.
UNKNOWN_TYPE = "Value error, unknown type {!r}"
INCOMPLETE_GIT = "Value error, type 'git' needs a url and a commit_hash"
GIT = {"type": "git", "url": "https://example.com/heretic", "commit_hash": "abc"}
INVALID_METADATA: list[tuple[dict[str, Any], str]] = [
    ({"type": "svn"}, UNKNOWN_TYPE.format("svn")),
    ({"type": "PyPI"}, UNKNOWN_TYPE.format("PyPI")),
    # Written for an installation from a URL that is neither Git nor a folder,
    # which Heretic can't show.
    ({"type": "unknown"}, UNKNOWN_TYPE.format("unknown")),
    ({"type": None}, UNKNOWN_TYPE.format(None)),
    ({k: v for k, v in GIT.items() if k != "url"}, INCOMPLETE_GIT),
    ({k: v for k, v in GIT.items() if k != "commit_hash"}, INCOMPLETE_GIT),
    (GIT | {"url": None}, INCOMPLETE_GIT),
    (GIT | {"commit_hash": 1}, INCOMPLETE_GIT),
]
VALID_METADATA: list[dict[str, Any]] = [
    {"type": "pypi"},
    {"type": "local"},
    GIT,
    GIT | {"requested_revision": None},
    {},
]

UNSUPPORTED_VERSION = (
    "Unsupported file format version: {}. This version of Heretic reads version 4 "
    "(plugin-based) reproduce.json files. Older files were produced before the "
    "introduction of the plugin system and are not supported. Please install "
    "Heretic 1.4 to use these files."
)

# The name of the abliteration modifier, as Heretic shows it.
MPOA = "Magnitude-Preserving Orthogonal Ablation (MPOA)"

# A file that the reproduction must not read, and the content of an ordinary one.
DECOY = "not a weight file\n"
NOTES = "notes about the model\n"

# A name that leads into a folder next to the one the model is saved to
# ("model"), whose name begins with that folder's name.
SIBLING = "../model-backup/decoy.txt"


def reproduce_json(
    config: dict[str, Any],
    include_system_information: bool = False,
) -> dict[str, Any]:
    """
    Returns the reproduce.json that an upload of a trial with the given settings
    and the parameters and scores above creates, without hashes. Like a real run,
    it stores the response prefix, so that a reproduction doesn't determine it
    from the response prefix test prompts, which it doesn't store.
    """

    return json.loads(
        generate_reproduce_json(
            InitOnlySettings.model_validate(config | {"response_prefix": ""}),
            create_trial(
                values=[],
                user_attrs={"parameters": PARAMETERS, "scores": SCORES},
            ),
            timestamp="2026-01-01T00:00:00",
            uploaded_model_hashes={},
            include_system_information=include_system_information,
        )
    )


def changed(data: dict[str, Any], field: str, *value: Any) -> dict[str, Any]:
    """
    Returns a copy of the data in which the field at the given location
    has the given value, or is missing if no value is given.
    """

    data = copy.deepcopy(data)
    *parents, name = [
        int(part) if part.isdigit() else part for part in field.split(".")
    ]
    container: Any = data

    for parent in parents:
        container = container[parent]

    if value:
        container[name] = value[0]
    else:
        del container[name]

    return data


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class QuietHandler(SimpleHTTPRequestHandler):
    """
    Serves files without logging every request to standard error, and answers
    /cut-short.json like a server that closes the connection too early.
    """

    def do_GET(self) -> None:
        if self.path == "/cut-short.json":
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.end_headers()
            self.wfile.write(b'{"version"')
        else:
            super().do_GET()

    def log_message(self, format: str, *args: Any) -> None:
        pass


class LoadReproductionInformationTests(unittest.TestCase):
    directory: Path
    url: str
    valid: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        cls.directory = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.valid = reproduce_json({"model": "tiny-model"})

        # Serves the files of the directory, so that each can also be read by URL.
        server = ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(QuietHandler, directory=str(cls.directory))
        )
        cls.addClassCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cls.addClassCleanup(server.shutdown)
        cls.url = f"http://127.0.0.1:{server.server_address[1]}"

    def write(self, name: str, content: str | bytes) -> str:
        """Writes a file to the directory of the class, and returns its path."""

        path = self.directory / name
        path.parent.mkdir(parents=True, exist_ok=True)

        if isinstance(content, str):
            path.write_text(content, encoding="utf-8")
        else:
            path.write_bytes(content)

        return str(path)

    def sources(self, name: str, content: str | bytes) -> tuple[str, str]:
        """Writes a file, and returns its path and its URL."""

        return self.write(name, content), f"{self.url}/{name}"

    def load(self, rule: str, path: str) -> dict[str, Any]:
        """Loads the file, or fails with the rule if it is refused."""

        try:
            return load_reproduction_information(path)
        except Exception as error:
            self.fail(f"{rule}: {error!r}")

    def check_refused(self, rule: str, path: str, message: str) -> None:
        """
        Checks that loading the file raises a HereticError, which exits with
        status 1, whose message matches the regular expression `message`.
        """

        with self.subTest(path=path):
            with self.assertRaises(Exception, msg=rule) as raised:
                load_reproduction_information(path)

            error = raised.exception
            self.assertIs(type(error), HereticError, f"{rule}: {error!r}")
            self.assertRegex(str(error), message, rule)

            # The response to a request that failed stays open until it is closed.
            if isinstance(error.__cause__, HTTPError):
                error.__cause__.close()

    def check_invalid(self, rule: str, name: str, data: Any, problem: str) -> None:
        """
        Checks that loading the data as a file is refused with the given problem.
        """

        path = self.write(name, json.dumps(data))
        message = f"Invalid reproduction information in {path}: {problem}"
        self.check_refused(rule, path, f"^{re.escape(message)}$")

    def test_files_that_cannot_be_read(self) -> None:
        rule = (
            "a reproduce file that can't be read must be refused with a message "
            "that names its path and the problem"
        )
        missing = str(self.directory / "missing.json")
        folder = str(self.directory / "folder.json")
        Path(folder).mkdir()

        for path, problem in (
            (missing, f"[Errno 2] No such file or directory: '{missing}'"),
            (folder, f"[Errno 21] Is a directory: '{folder}'"),
            # Can only be given in config.toml.
            ("a\0b.json", "embedded null byte"),
        ):
            message = f"Can't read the reproduction information from {path}: {problem}"
            self.check_refused(rule, path, f"^{re.escape(message)}$")

    def test_urls_that_cannot_be_read(self) -> None:
        rule = (
            "a reproduce file at a URL that can't be read must be refused with "
            "a message that names the URL and the problem"
        )

        # Bound, but not listening, so that connecting to it is refused.
        closed = self.enterContext(socket.socket())
        closed.bind(("127.0.0.1", 0))
        closed_url = f"http://127.0.0.1:{closed.getsockname()[1]}/reproduce.json"

        for url, problem in (
            (closed_url, "<urlopen error [Errno 111] Connection refused>"),
            (f"{self.url}/missing.json", "HTTP Error 404: File not found"),
            # Named as given, not by the raw URL that was requested.
            (f"{self.url}/blob/main/missing.json", "HTTP Error 404: File not found"),
            (
                f"{self.url}/cut-short.json",
                "IncompleteRead(10 bytes read, 90 more expected)",
            ),
            ("http://[::1/reproduce.json", "Invalid IPv6 URL"),
            ("http://127.0.0.1:port/reproduce.json", "nonnumeric port: 'port'"),
        ):
            message = f"Can't read the reproduction information from {url}: {problem}"
            self.check_refused(rule, url, f"^{re.escape(message)}$")

    def test_urls_are_read_from_their_raw_location(self) -> None:
        rule = (
            "a reproduce file at the URL of its page on Hugging Face, GitHub or "
            "Codeberg must be read from the raw file, whatever the case of the scheme"
        )

        for name in ("raw/main/reproduce.json", "raw/branch/main/reproduce.json"):
            self.write(name, json.dumps(self.valid))

        for url in (
            f"{self.url}/blob/main/reproduce.json",
            f"{self.url}/src/branch/main/reproduce.json",
            f"HTTP{self.url.removeprefix('http')}/raw/main/reproduce.json",
        ):
            with self.subTest(url=url):
                self.assertEqual(self.load(rule, url), self.valid, rule)

    def test_text_that_is_not_json(self) -> None:
        rule = (
            "a reproduce file that is not JSON must be refused with a message "
            "that names its path and says so"
        )

        for name, content, problem in (
            ("truncated.json", '{"version":', "line 1 column 12 (char 11)"),
            ("empty.json", "", "line 1 column 1 (char 0)"),
        ):
            for path in self.sources(name, content):
                message = f"The reproduction information in {path} is not valid JSON: "
                self.check_refused(
                    rule,
                    path,
                    f"^{re.escape(message)}Expecting value: {re.escape(problem)}$",
                )

    def test_text_that_is_not_utf8(self) -> None:
        rule = (
            "a reproduce file that is not UTF-8 text must be refused with a message "
            "that names its path and says so"
        )

        for name, content in (
            ("latin1.json", '{"version": "4", "note": "café"}'.encode("latin-1")),
            ("utf16.json", json.dumps(self.valid).encode("utf-16")),
        ):
            for path in self.sources(name, content):
                message = f"The reproduction information in {path} is not UTF-8 text: "
                self.check_refused(
                    rule, path, f"^{re.escape(message)}'utf-8' codec can't decode byte"
                )

    def test_values_that_are_not_objects(self) -> None:
        rule = (
            "a reproduce file whose value is not a JSON object must be refused "
            "with a message that names its path and says so"
        )

        for name, content in (
            ("list.json", "[1, 2]"),
            ("null.json", "null"),
            ("text.json", '"version 4"'),
        ):
            for path in self.sources(name, content):
                message = f"The reproduction information in {path} is not a JSON object"
                self.check_refused(rule, path, f"^{re.escape(message)}$")

    def test_unsupported_versions(self) -> None:
        rule = (
            "a reproduce file of another version must be refused by its version, "
            "before its fields are checked"
        )

        for version in ("3", "5"):
            path = self.write(
                f"version{version}.json", json.dumps({"version": version})
            )
            message = UNSUPPORTED_VERSION.format(version)
            self.check_refused(rule, path, f"^{re.escape(message)}$")

    def test_missing_fields(self) -> None:
        rule = (
            "a reproduce file that lacks a field that Heretic reads must be refused "
            "with a message that names the field"
        )

        for field in REQUIRED_FIELDS:
            self.check_invalid(
                rule,
                f"missing-{field}.json",
                changed(self.valid, field),
                f"{field}: Field required",
            )

    def test_fields_of_the_wrong_type(self) -> None:
        rule = (
            "a reproduce file in which a field that Heretic reads has a value of "
            "the wrong type must be refused with a message that names the field"
        )

        for index, (field, value, problem) in enumerate(INVALID_FIELDS):
            data = changed(self.valid, "hashes", {"model": "0" * 64})
            self.check_invalid(
                rule,
                f"invalid-{index}.json",
                changed(data, field, value),
                f"{field}: {problem}",
            )

    def test_invalid_metadata(self) -> None:
        rule = (
            "a reproduce file whose installation of Heretic has a type that "
            "Heretic doesn't know, or lacks what that type needs, must be refused "
            "with a message that names the metadata"
        )

        for index, (metadata, problem) in enumerate(INVALID_METADATA):
            self.check_invalid(
                rule,
                f"metadata-{index}.json",
                changed(self.valid, "environment.heretic.metadata", metadata),
                f"environment.heretic.metadata: {problem}",
            )

    def test_first_problem_is_reported(self) -> None:
        rule = (
            "of several problems in a reproduce file, the first one in the file "
            "must be reported"
        )
        data = changed(changed(self.valid, "hashes"), "environment.heretic.version")

        self.check_invalid(
            rule,
            "two-problems.json",
            data,
            "environment.heretic.version: Field required",
        )

    def test_valid_files_are_accepted(self) -> None:
        rule = (
            "a reproduce file that Heretic wrote must be read as it is, with or "
            "without system information, for every type of installation that it "
            "can read"
        )
        files = {
            "valid.json": self.valid,
            "system.json": reproduce_json(
                {"model": "tiny-model"}, include_system_information=True
            ),
        }

        for index, metadata in enumerate(VALID_METADATA):
            files[f"valid-{index}.json"] = changed(
                self.valid, "environment.heretic.metadata", metadata
            )

        for name, data in files.items():
            with self.subTest(name=name):
                text = json.dumps(data)
                self.assertEqual(
                    self.load(rule, self.write(name, text)), json.loads(text), rule
                )


class ReproduceFileCliTests(unittest.TestCase):
    refused_names: list[str]
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        valid = reproduce_json(tomllib.loads(write_tiny_model(root)))
        # A reproduction that is attempted saves to "out" without asking.
        attempted = ("--save-directory", "out", "--ignore-mismatches", "true")

        # The folder the run with the hash names saves to. It holds an ordinary
        # file, a link to the decoy outside it and a link to itself. The hashes
        # of the decoys would match. The decoy folder can't be hashed at all.
        saved = root / "saved"
        saved.mkdir()
        (saved / "notes.txt").write_text(NOTES, encoding="utf-8")
        (root / "decoy.txt").write_text(DECOY, encoding="utf-8")
        (root / "decoy-folder").mkdir()
        (root / "model-backup").mkdir()
        (root / "model-backup" / "decoy.txt").write_text(DECOY, encoding="utf-8")
        (saved / "link.txt").symlink_to("../decoy.txt")
        (saved / "loop.txt").symlink_to("loop.txt")
        cls.refused_names = [
            # Can't be resolved at all.
            "a\0b.txt",
            "../decoy.txt",
            "link.txt",
            str(saved / "notes.txt"),
            str(root / "decoy-folder"),
            # Printed as it is, not as markup.
            "../[red]missing[/red].txt",
        ]
        # The two names that can't be checked come before the ordinary one,
        # which must still be checked after them.
        hashes = {
            "a\0b.txt": "0" * 64,
            "loop.txt": "0" * 64,
            "notes.txt": sha256(NOTES),
            "../decoy.txt": sha256(DECOY),
            "link.txt": sha256(DECOY),
            str(saved / "notes.txt"): sha256(NOTES),
            str(root / "decoy-folder"): "0" * 64,
            "../[red]missing[/red].txt": "0" * 64,
        }

        # The environment of this one differs in any case.
        mismatched = changed(valid, "environment.pytorch_version", "0")

        # For each run: the arguments, the reproduce.json, and the keys that are
        # typed. The runs that load the model come first, so that they start first.
        runs: dict[str, tuple[tuple[str, ...], dict[str, Any] | None, str]] = {
            "parameters": (
                attempted,
                changed(valid, "parameters", {"nonsense": 1}),
                "",
            ),
            "parameters of the wrong type": (
                attempted,
                changed(valid, "parameters.direction_index", "half"),
                "",
            ),
            "hash names": (
                ("--save-directory", "../saved", "--ignore-mismatches", "true"),
                changed(valid, "hashes", hashes),
                "",
            ),
            "one hash name": (
                ("--save-directory", "../model", "--ignore-mismatches", "true"),
                changed(valid, "hashes", {SIBLING: sha256(DECOY)}),
                "",
            ),
            "missing file": ((), None, ""),
            "invalid settings": (
                attempted,
                changed(valid, "settings.batch_size", -1),
                "",
            ),
            "refused": (("--ignore-mismatches", "false"), mismatched, ""),
            # The keys go up from the first entry of the menu to the last one,
            # "Exit program", and choose it.
            "exit program": ((), mismatched, "\x1b[A" + "\r"),
        }
        cls.runs = start_runs(
            cls,
            {
                name: partial(
                    run_heretic,
                    root / name.replace(" ", "-"),
                    ("--reproduce", "reproduce.json", *arguments),
                    {} if data is None else {"reproduce.json": json.dumps(data)},
                    keys,
                )
                for name, (arguments, data, keys) in runs.items()
            },
        )

    def check_error(self, run: str, rule: str, message: str) -> list[str]:
        """
        Checks that the run exited with status 1 after reporting the error once,
        last, and returns the lines of its output.
        """

        check_run(self, self.runs[run], rule, 1, f"(?m)^{re.escape(message)}$")
        lines = self.runs[run].result().stdout.splitlines()
        self.assertEqual(
            [line for line in lines if line.startswith("Error")],
            [message],
            f"{rule}, and report it once",
        )
        self.assertEqual(lines[-1], message, f"{rule}, and stop there")
        return lines

    def check_before_the_model(self, run: str, rule: str) -> None:
        self.assertNotIn(
            "Loading model",
            self.runs[run].result().stdout,
            f"{rule}, before the model is loaded",
        )

    def test_file_that_cannot_be_read(self) -> None:
        rule = "a reproduce file that can't be read must exit with status 1"
        self.check_error(
            "missing file",
            rule,
            "Error: Can't read the reproduction information from reproduce.json: "
            "[Errno 2] No such file or directory: 'reproduce.json'",
        )
        self.check_before_the_model("missing file", rule)

    def test_invalid_settings(self) -> None:
        rule = (
            "a reproduce file with an invalid setting must exit with status 1 "
            "and name the setting by its location in the file"
        )
        self.check_error(
            "invalid settings",
            rule,
            "Error: Invalid reproduction information in reproduce.json: "
            "settings.batch_size: Input should be greater than or equal to 0",
        )
        self.check_before_the_model("invalid settings", rule)

    def test_refused_reproduction(self) -> None:
        rule = (
            "a reproduction that ignore_mismatches = false refuses must exit with "
            "status 1 and say why"
        )
        self.check_error(
            "refused",
            rule,
            "Error: The reproduction was not attempted, because the environment "
            "differs from the original one, and ignore_mismatches is false.",
        )
        self.assertIn("Package Mismatches", self.runs["refused"].result().stdout, rule)
        self.check_before_the_model("refused", rule)

    def test_exit_program_at_the_mismatches(self) -> None:
        rule = (
            "choosing 'Exit program' when the environment differs must exit with "
            "status 0, without an error"
        )
        check_run(
            self, self.runs["exit program"], rule, 0, "How would you like to proceed"
        )
        output = self.runs["exit program"].result().stdout
        self.assertNotIn("Error", output, rule)
        self.check_before_the_model("exit program", rule)

    def test_parameters_that_the_modifier_rejects(self) -> None:
        rule = (
            "a reproduce file whose parameters the modifier rejects must exit with "
            "status 1 and name the parameters and the modifier"
        )
        lines = self.check_error(
            "parameters",
            rule,
            "Error: Invalid reproduction information in reproduce.json: parameters: "
            f"not accepted by the modifier {MPOA}: KeyError: 'direction_index'",
        )
        self.assertNotIn("* Parameters:", lines, f"{rule}, before showing them")

    def test_parameters_that_the_modifier_cannot_show(self) -> None:
        rule = (
            "a reproduce file whose parameters the modifier accepts, but can't show, "
            "must exit with status 1 and name the parameters and the modifier"
        )
        lines = self.check_error(
            "parameters of the wrong type",
            rule,
            "Error: Invalid reproduction information in reproduce.json: parameters: "
            f"not accepted by the modifier {MPOA}: ValueError: Unknown format code 'f' "
            "for object of type 'str'",
        )
        self.assertNotIn("* Parameters:", lines, f"{rule}, before showing them")

    def test_hash_names_outside_the_folder(self) -> None:
        rule = (
            "hash entries whose names are absolute or lead outside the folder the "
            "model is saved to must be refused without reading the file, and "
            "a predefined reproduction must then exit with status 1"
        )
        lines = self.check_error(
            "hash names",
            rule,
            "Error: 6 of the hashes were not verified, because their names are "
            "absolute or lead outside the folder.",
        )
        self.assertIn("Model saved to ../saved.", lines, rule)
        self.assertEqual(
            [line for line in lines if "Hash matches" in line],
            ["notes.txt: Hash matches"],
            f"{rule}, and still verify the ordinary file after names that can't "
            "be resolved",
        )
        self.assertIn(
            "loop.txt: File not found",
            lines,
            f"{rule}, and take a link loop in the folder for a missing file",
        )

        for name in self.refused_names:
            self.assertIn(
                f"{name}: Refused, because the name is absolute or leads outside "
                "the folder",
                lines,
                f"{rule}, and name each refused entry",
            )

    def test_one_hash_name_in_a_folder_next_to_it(self) -> None:
        rule = (
            "a hash entry whose name leads into a folder next to the one the model "
            "is saved to, whose name begins with that folder's name, must be "
            "refused, and a single refused entry must make a predefined "
            "reproduction exit with status 1"
        )
        lines = self.check_error(
            "one hash name",
            rule,
            "Error: 1 of the hashes were not verified, because their names are "
            "absolute or lead outside the folder.",
        )
        self.assertIn(
            f"{SIBLING}: Refused, because the name is absolute or leads outside "
            "the folder",
            lines,
            rule,
        )


if __name__ == "__main__":
    unittest.main()
