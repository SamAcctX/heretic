# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import contextlib
import hashlib
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
import tomllib
import unittest
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import tomli_w
from manual_passes import (
    NAMESPACE,
    check,
    fingerprint,
    main,
    passes_file,
    proof_file,
    require_checkout,
    run_and_record,
)

ROOT = Path(__file__).resolve().parent.parent

# The code that only a manual test suite can test. Adding or removing an entry
# of tests/manual/passes.toml is a deliberate change of this list. Code that
# only the upload calls but that doesn't need the Hub (get_readme_intro and the
# generate_... functions of utils.py) is not in it: automated tests can run it.
# Of the code for GPUs, only that for NVIDIA GPUs is in it: no GPU of another
# vendor is at hand to run a manual test suite on. All of it is optional: a
# pass of either suite needs what a contributor may not have.
GUARDED = [
    {
        "suite": "hf_upload.py",
        "file": "src/heretic/main.py",
        "function": "run",
        "case": "upload",
        "optional": True,
    },
    {
        "suite": "hf_upload.py",
        "file": "src/heretic/utils.py",
        "function": "upload_reproduce_folder",
        "optional": True,
    },
    {
        "suite": "hf_upload.py",
        "file": "src/heretic/utils.py",
        "function": "create_reproduce_folder",
        "optional": True,
    },
    {
        "suite": "hf_upload.py",
        "file": "src/heretic/reproduce.py",
        "function": "collect_reproducibles",
        "optional": True,
    },
    {
        "suite": "gpu.py",
        "file": "src/heretic/system.py",
        "function": "empty_cache",
        "if": "torch.cuda.is_available()",
        "optional": True,
    },
    {
        "suite": "gpu.py",
        "file": "src/heretic/system.py",
        "function": "get_nvidia_driver_version",
        "optional": True,
    },
    {
        "suite": "gpu.py",
        "file": "src/heretic/system.py",
        "function": "get_accelerator_info_dict",
        "if": "torch.cuda.is_available()",
        "optional": True,
    },
    {
        "suite": "gpu.py",
        "file": "src/heretic/utils.py",
        "function": "print_memory_usage",
        "if": "torch.cuda.is_available()",
        "optional": True,
    },
    {
        "suite": "gpu.py",
        "file": "src/heretic/utils.py",
        "function": "generate_reproduce_readme",
        "if": "torch.cuda.is_available()",
        "optional": True,
    },
]

# Sample code for the tests below. Two manual test suites guard parts of it.
ALPHA = '''\
import os


def unguarded(value):
    return value + 1


def send(token, count=1):
    # Sends the token.
    kind = "Private"

    if count:
        label = f"sent {token!r} → {os.sep.join(['ä', f'{count}'])}"
        return label

    return f"""nothing sent
    for {token}"""


def run(action):
    ready = True

    match action:
        case "upload":
            send(
                action,
                count=2,
            )
        case "save":
            ready = False

    return ready
'''

# The match statement of the sample code above.
MATCH = ALPHA[ALPHA.index("    match action:") : ALPHA.index("\n    return ready")]

BETA = """\
def measure(device):
    return device * 2


def run(action):
    match action:
        case "chat":
            return 1
        case 3:
            return 3
        case _:
            return 0


def clear(device):
    used = device.used()

    if device.is_cuda():
        device.clear(
            "all",
        )
        device.wait()
    elif (
        device.is_cpu()
        and used
    ):
        device.clear("some")
    else:
        used = 4 if device.is_cuda() else 5

    if device.is_cuda() or used:
        used += 1

    return used
"""

# The names of the two suites start alike: only the whole name tells them apart.
SEND = {"suite": "one.py", "file": "src/pkg/alpha.py", "function": "send"}
UPLOAD = {
    "suite": "one.py",
    "file": "src/pkg/alpha.py",
    "function": "run",
    "case": "upload",
}
SAVE = {
    "suite": "one_more.py",
    "file": "src/pkg/alpha.py",
    "function": "run",
    "case": "save",
}
MEASURE = {"suite": "one_more.py", "file": "src/pkg/beta.py", "function": "measure"}
CHAT = {
    "suite": "one_more.py",
    "file": "src/pkg/beta.py",
    "function": "run",
    "case": "chat",
}
CUDA = {
    "suite": "one.py",
    "file": "src/pkg/beta.py",
    "function": "clear",
    "if": "device.is_cuda()",
}
# An elif, with its condition over several lines.
CPU = {
    "suite": "one_more.py",
    "file": "src/pkg/beta.py",
    "function": "clear",
    "if": "device.is_cpu() and used",
}

# The fingerprints of the sample code. They are recorded in passes.toml on one
# Python version and compared on all others, so they must be the same everywhere.
FINGERPRINTS = [
    (SEND, "be53dc6bd81804bf13f780660dc578484586cddf5e4e0802723ec50b18cbe9a9"),
    (UPLOAD, "70002d0627a460712dce3309881e6b74d2e91944d2b92e7aebd29dfec3c9c192"),
    (SAVE, "2f5765e1b2565427e9749298f4f17d6329ccd60eb8fa4f4401272f51f2ad864f"),
    (MEASURE, "403b976618215e5df2c5ef046cecd833fd2fd8a7e94235220dad6e1c4a7022ce"),
    (CHAT, "5d3415405ac856a703f6043d939c166448a2fa401e6ed8eaba11743f6da51f91"),
    (CUDA, "ce8a02d66dcf63fa983925ba7f20fb6d35b6a99f8b1533a8968667777104c14c"),
    (CPU, "337714d9120fb1f7324c5ba6442cfc4dfd3aeb3c96081cb25f2787877545ad97"),
]

NEVER = "{} has never passed its manual tests: run tests/manual/{}"

NEVER_PASSED = [
    NEVER.format("src/pkg/alpha.py: send()", "one.py"),
    NEVER.format('src/pkg/alpha.py: case "upload" of run()', "one.py"),
    NEVER.format('src/pkg/alpha.py: case "save" of run()', "one_more.py"),
    NEVER.format("src/pkg/beta.py: measure()", "one_more.py"),
    NEVER.format('src/pkg/beta.py: case "chat" of run()', "one_more.py"),
    NEVER.format('src/pkg/beta.py: "if device.is_cuda():" in clear()', "one.py"),
    NEVER.format(
        'src/pkg/beta.py: "if device.is_cpu() and used:" in clear()', "one_more.py"
    ),
]

NOT_ALLOWED = (
    "tests/manual/proofs/one.json is not signed by a key in "
    "tests/manual/allowed_signers, or its signature can't be read"
)

DOES_NOT_VERIFY = (
    "the signature of tests/manual/proofs/one.json does not verify: the file was "
    "changed after it was signed, or the signature is not one of a proof"
)

SIGNED = (
    "The pass is proven by tests/manual/proofs/one.json and "
    "tests/manual/proofs/one.json.sig: commit both.\n"
)

# How a suite says to sign its proof, after why it isn't signed.
HOW_TO_SIGN = """

Sign it with your SSH key, in {}, and commit it and tests/manual/proofs/one.json.sig:

    ssh-keygen -Y sign -n heretic-manual-pass -f <key> tests/manual/proofs/one.json
"""

# The guarded code of the suite one.py, as the messages name it.
ONE = [
    "src/pkg/alpha.py: send()",
    'src/pkg/alpha.py: case "upload" of run()',
    'src/pkg/beta.py: "if device.is_cuda():" in clear()',
]

# What a proof says about the machine, for the sample suites.
MACHINE = {"python": "3.99.0", "torch_cuda": "99.1", "cuda_devices": 3}

# What the proof of a pass on this machine says about it, by default. The
# project installs the CPU build of PyTorch, with which CUDA sees no device.
CPU_MACHINE = {
    "python": ".".join(str(part) for part in sys.version_info[:3]),
    "torch_cuda": None,
    "cuda_devices": 0,
}

CHANGED_SEND = (
    "src/pkg/alpha.py: send() changed since the last manual pass "
    "on 2026-01-02: run tests/manual/one.py"
)
CHANGED_UPLOAD = (
    'src/pkg/alpha.py: case "upload" of run() changed since the last manual pass '
    "on 2026-01-02: run tests/manual/one.py"
)
CHANGED_SAVE = (
    'src/pkg/alpha.py: case "save" of run() changed since the last manual pass '
    "on 2026-03-04: run tests/manual/one_more.py"
)
CHANGED_MEASURE = (
    "src/pkg/beta.py: measure() changed since the last manual pass "
    "on 2026-03-04: run tests/manual/one_more.py"
)
CHANGED_CHAT = (
    'src/pkg/beta.py: case "chat" of run() changed since the last manual pass '
    "on 2026-03-04: run tests/manual/one_more.py"
)
CHANGED_CUDA = (
    'src/pkg/beta.py: "if device.is_cuda():" in clear() changed since the last '
    "manual pass on 2026-01-02: run tests/manual/one.py"
)
CHANGED_CPU = (
    'src/pkg/beta.py: "if device.is_cpu() and used:" in clear() changed since the '
    "last manual pass on 2026-03-04: run tests/manual/one_more.py"
)


def passes(test: unittest.TestCase) -> None:
    pass


def fails(test: unittest.TestCase) -> None:
    test.fail("this sample test fails")


# Marking a function as an expected failure changes the function itself,
# so the two below must not be the two above.
@unittest.expectedFailure
def fails_as_expected(test: unittest.TestCase) -> None:
    test.fail("this sample test fails, as expected")


@unittest.expectedFailure
def passes_unexpectedly(test: unittest.TestCase) -> None:
    pass


def skips(test: unittest.TestCase) -> None:
    test.skipTest("this sample test is skipped")


def raises(test: unittest.TestCase) -> None:
    raise RuntimeError("this sample test raises an error")


def breaks(test: type[unittest.TestCase]) -> None:
    raise RuntimeError("this sample suite can't be set up")


def cleanup_fails() -> None:
    raise RuntimeError("this sample suite can't be cleaned up")


def leaves_a_mess(test: type[unittest.TestCase]) -> None:
    # As when a repository that a suite has created can't be deleted.
    test.addClassCleanup(cleanup_fails)


# Sample manual test suites, by what happens when they are run. They are built
# when needed, because the test runner would collect them from this module.
SUITES: dict[str, dict[str, Any]] = {
    "every test passes": {"test_first": passes, "test_second": passes},
    "the only test passes": {"test_only": passes},
    "the first test fails": {"test_first": fails, "test_second": passes},
    "the last test fails": {"test_first": passes, "test_second": fails},
    "a test is skipped": {"test_first": passes, "test_second": skips},
    "a test is expected to fail": {
        "test_first": passes,
        "test_second": fails_as_expected,
    },
    "a test passes although it is expected to fail": {
        "test_first": passes,
        "test_second": passes_unexpectedly,
    },
    "the first test raises an error": {"test_first": raises, "test_second": passes},
    "the last test raises an error": {"test_first": passes, "test_second": raises},
    "the suite can't be cleaned up": {
        "setUpClass": classmethod(leaves_a_mess),
        "test_first": passes,
    },
    "the suite can't be set up": {
        "setUpClass": classmethod(breaks),
        "test_first": passes,
    },
    "there are no tests": {},
}


def sample_suite(outcome: str) -> type[unittest.TestCase]:
    return type("SampleSuite", (unittest.TestCase,), SUITES[outcome])


def run_suite(root: Path, outcome: str, suite: str, date: str, commit: str) -> bool:
    # Keeps the report of the sample suite out of the report of these tests.
    with contextlib.redirect_stderr(io.StringIO()):
        return run_and_record(root, suite, sample_suite(outcome), date, commit, MACHINE)


def refused(reason: str) -> list[str]:
    """The messages for the guarded code of one.py if its proof is refused."""

    return [f"{code} has no valid manual pass: {reason}" for code in ONE]


def contents(folder: Path) -> dict[str, str]:
    """The hash of each file in a folder and its subfolders, by its path there."""

    return {
        path.relative_to(folder).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in folder.rglob("*")
        if path.is_file()
    }


def restore_environment(saved: dict[str, str]) -> None:
    os.environ.clear()
    os.environ.update(saved)


class ManualPassesTests(unittest.TestCase):
    # Every message of a check, not only the first that differs.
    maxDiff = None
    # Throwaway SSH keys, made for these tests: "owner" is an allowed signer
    # of the proofs, "stranger" is not.
    keys: Path
    root: Path

    @classmethod
    def setUpClass(cls) -> None:
        cls.keys = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))

        for name in ("owner", "stranger"):
            subprocess.run(
                ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", ""]
                + ["-f", str(cls.keys / name)],
                check=True,
            )

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "src" / "pkg").mkdir(parents=True)
        self.write_code()
        passes_file(self.root).parent.mkdir(parents=True)
        passes_file(self.root).write_text(
            tomli_w.dumps({"guarded": [SEND, UPLOAD, SAVE, MEASURE, CHAT, CUDA, CPU]}),
            encoding="utf-8",
        )
        (self.root / "tests" / "manual" / "allowed_signers").write_text(
            f"owner@example.com {self.public_key('owner')}\n", encoding="utf-8"
        )

    def public_key(self, key: str) -> str:
        """The type and the data of a throwaway public key, without its comment."""

        text = (self.keys / f"{key}.pub").read_text(encoding="utf-8")
        return " ".join(text.split()[:2])

    def write_code(self) -> None:
        (self.root / "src" / "pkg" / "alpha.py").write_text(ALPHA, encoding="utf-8")
        (self.root / "src" / "pkg" / "beta.py").write_text(BETA, encoding="utf-8")

    def sign(self, suite: str, key: str = "owner", namespace: str = NAMESPACE) -> None:
        path = proof_file(self.root, suite)
        Path(f"{path}.sig").unlink(missing_ok=True)
        subprocess.run(
            ["ssh-keygen", "-Y", "sign", "-n", namespace]
            + ["-f", str(self.keys / key), str(path)],
            capture_output=True,
            check=True,
        )

    def proof(self, suite: str) -> dict[str, Any]:
        return json.loads(proof_file(self.root, suite).read_text(encoding="utf-8"))

    def proofs(self) -> dict[str, bytes]:
        """The files in the folder of the proofs, by name."""

        folder = self.root / "tests" / "manual" / "proofs"
        return {path.name: path.read_bytes() for path in folder.glob("*")}

    def record_passes(self) -> None:
        run_suite(self.root, "every test passes", "one.py", "2026-01-02", "1" * 40)
        run_suite(
            self.root, "the only test passes", "one_more.py", "2026-03-04", "2" * 40
        )
        self.sign("one.py")
        self.sign("one_more.py")

    def guard(self, *entries: dict[str, Any]) -> None:
        """Writes passes.toml with these entries."""

        passes_file(self.root).write_text(
            tomli_w.dumps({"guarded": list(entries)}), encoding="utf-8"
        )

    def edit(self, file: str, old: str, new: str) -> None:
        path = self.root / "src" / "pkg" / file
        text = path.read_text(encoding="utf-8")
        self.assertEqual(text.count(old), 1, f"{old!r} must be in {file} once")
        path.write_text(text.replace(old, new), encoding="utf-8")

    def test_code_that_has_not_changed_since_its_manual_pass_is_not_reported(
        self,
    ) -> None:
        self.record_passes()

        self.assertEqual(
            check(self.root),
            [],
            "code that is the same as at its last manual pass must not be reported",
        )

    def test_a_changed_token_is_reported_for_the_code_it_is_in(self) -> None:
        self.record_passes()

        # For each change: the file, the old and the new text, and the report.
        changes = [
            ("alpha.py", "count=1", "count=3", CHANGED_SEND),
            ("alpha.py", "return label", "return token", CHANGED_SEND),
            ("alpha.py", "return label", "returnlabel", CHANGED_SEND),
            ("alpha.py", "return label", "return\n        label", CHANGED_SEND),
            ("alpha.py", "if count:", "if not count:", CHANGED_SEND),
            ("alpha.py", '"Private"', '"Public"', CHANGED_SEND),
            ("alpha.py", '"Private"', '"private"', CHANGED_SEND),
            # Other quotes leave the meaning as it is, but the text of
            # the token is another one. The formatter keeps the quotes as they are.
            ("alpha.py", '"Private"', "'Private'", CHANGED_SEND),
            ("alpha.py", '"sent {token', '"Sent {token', CHANGED_SEND),
            ("alpha.py", '"sent {token', '"sent  {token', CHANGED_SEND),
            ("alpha.py", "{token!r}", "{token!s}", CHANGED_SEND),
            ("alpha.py", "{token!r}", "{ token!r}", CHANGED_SEND),
            ("alpha.py", "f'{count}'", "f'{count:d}'", CHANGED_SEND),
            ("alpha.py", "nothing sent\n", "nothing sent\n\n", CHANGED_SEND),
            ("alpha.py", "def send", "@print\ndef send", CHANGED_SEND),
            ("alpha.py", "        return label", "    return label", CHANGED_SEND),
            ("alpha.py", "count=2", "count=3", CHANGED_UPLOAD),
            # The comma after the last argument is a token too.
            ("alpha.py", "count=2,\n", "count=2\n", CHANGED_UPLOAD),
            ("alpha.py", "action,\n", "", CHANGED_UPLOAD),
            (
                "alpha.py",
                "count=2,\n            )",
                "count=2,\n            ).strip()",
                CHANGED_UPLOAD,
            ),
            (
                "alpha.py",
                "send(\n                action,\n                count=2,\n            )",
                "if ready:\n                send(action, count=2)",
                CHANGED_UPLOAD,
            ),
            ("alpha.py", 'case "upload":', 'case "upload" if ready:', CHANGED_UPLOAD),
            ("alpha.py", "ready = False", "ready = None", CHANGED_SAVE),
            (
                "alpha.py",
                "ready = False",
                "ready = False\n            send(1)",
                CHANGED_SAVE,
            ),
            ("beta.py", "device * 2", "device + 2", CHANGED_MEASURE),
            (
                "beta.py",
                "def measure(device):",
                "def measure(device, unit):",
                CHANGED_MEASURE,
            ),
            ("beta.py", "return 1", "return 2", CHANGED_CHAT),
            ("beta.py", '"all"', '"none"', CHANGED_CUDA),
            ("beta.py", "device.wait()", "device.stop()", CHANGED_CUDA),
            ("beta.py", 'device.clear("some")', 'device.clear("all")', CHANGED_CPU),
            # The elif made an if of its own, and the brackets around its
            # condition removed: the condition is the same, the tokens are not.
            ("beta.py", "    elif (\n", "    if (\n", CHANGED_CPU),
            (
                "beta.py",
                "elif (\n        device.is_cpu()\n        and used\n    ):",
                "elif device.is_cpu() and used:",
                CHANGED_CPU,
            ),
        ]

        for file, old, new, report in changes:
            with self.subTest(old=old, new=new):
                self.write_code()
                self.edit(file, old, new)

                self.assertEqual(
                    check(self.root),
                    [report],
                    "a changed token must be reported for the guarded code it is in, "
                    "with the date of the last pass and the suite to run",
                )

    def test_several_changes_are_all_reported(self) -> None:
        self.record_passes()
        self.edit("alpha.py", "count=1", "count=3")
        self.edit("alpha.py", "count=2", "count=3")
        self.edit("alpha.py", "ready = False", "ready = None")
        self.edit("beta.py", "device * 2", "device + 2")
        self.edit("beta.py", "return 1", "return 2")
        self.edit("beta.py", '"all"', '"none"')
        self.edit("beta.py", 'device.clear("some")', 'device.clear("any")')

        self.assertEqual(
            check(self.root),
            [
                CHANGED_SEND,
                CHANGED_UPLOAD,
                CHANGED_SAVE,
                CHANGED_MEASURE,
                CHANGED_CHAT,
                CHANGED_CUDA,
                CHANGED_CPU,
            ],
            "every piece of guarded code that changed must be reported",
        )

    def test_a_change_that_is_not_a_changed_token_is_not_reported(self) -> None:
        self.record_passes()

        changes = [
            ("alpha.py", "# Sends the token.", "# Sends it."),
            ("alpha.py", "    # Sends the token.\n", ""),
            ("alpha.py", "return label\n", "return label  # Done.\n"),
            ("alpha.py", "        return label\n", "\n        return label\n"),
            ("alpha.py", "    return f", "\n    # Nothing.\n\n    return f"),
            ("alpha.py", "count=1", "count = 1"),
            (
                "alpha.py",
                "(token, count=1)",
                "(\n    token,  # What to send.\n    count=1\n)",
            ),
            ("alpha.py", "send(\n                action,", "send(action,"),
            ("alpha.py", "count=2,\n            )", "count=2,)"),
            (
                "alpha.py",
                '        case "upload":',
                '        # Sends.\n        case "upload":',
            ),
            ("alpha.py", "import os\n", "import os\nimport sys\n\n\n# More.\n"),
            ("beta.py", "def measure", "\n\n\ndef measure"),
            (
                "beta.py",
                "            return 1\n",
                "            # One.\n            return 1\n",
            ),
            ("beta.py", "if device.is_cuda():", "if device.is_cuda( ):"),
            (
                "beta.py",
                '        device.clear(\n            "all",\n        )',
                '        device.clear("all",)',
            ),
            (
                "beta.py",
                "elif (\n        device.is_cpu()\n        and used\n    ):",
                "elif (device.is_cpu() and used):",
            ),
        ]

        for file, old, new in changes:
            with self.subTest(old=old, new=new):
                self.write_code()
                self.edit(file, old, new)

                self.assertEqual(
                    check(self.root),
                    [],
                    "comments, blank lines, line breaks inside brackets and spaces "
                    "between tokens are not changes of the guarded code",
                )

    def test_a_change_outside_the_guarded_code_is_not_reported(self) -> None:
        self.record_passes()

        changes = [
            ("alpha.py", "return value + 1", "return value + 2"),
            ("alpha.py", "    return value + 1", "    if value:\n        return value"),
            (
                "alpha.py",
                '        case "upload":',
                '        case "none":\n            pass\n        case "upload":',
            ),
            ("alpha.py", "ready = True", "ready = None"),
            ("alpha.py", MATCH, "    if action:\n" + textwrap.indent(MATCH, "    ")),
            ("alpha.py", "match action:", "match action.lower():"),
            ("alpha.py", "return ready", "return not ready"),
            ("alpha.py", "def run(action):", "def run(action, more=None):"),
            ("alpha.py", "\n\ndef run", "\n\ndef other():\n    return 1\n\n\ndef run"),
            (
                "alpha.py",
                "\n\ndef run",
                "\n\nclass Sender:\n    def send(self):\n        return 1\n\n\ndef run",
            ),
            ("alpha.py", "\n\ndef run", "\n\nclass send:\n    pass\n\n\ndef run"),
            ("beta.py", "return 0", "return 2"),
            ("beta.py", "case _:", "case None:"),
            ("beta.py", "def run(action):", "@print\ndef run(action):"),
            ("beta.py", "used = device.used()", "used = device.free()"),
            # The else after the guarded if and elif, and the code after them.
            ("beta.py", "used = 4 if", "used = 6 if"),
            # An if statement whose condition only starts alike.
            ("beta.py", "used += 1", "used += 2"),
            ("beta.py", "    return used\n", "    return not used\n"),
        ]

        for file, old, new in changes:
            with self.subTest(old=old, new=new):
                self.write_code()
                self.edit(file, old, new)

                self.assertEqual(
                    check(self.root),
                    [],
                    "only a change inside the guarded function, case or if statement "
                    "counts, and only a function at the top level of the file is "
                    "that function",
                )

    def test_fingerprints_are_the_same_on_every_python_version(self) -> None:
        for entry, expected in FINGERPRINTS:
            with self.subTest(entry=entry):
                self.assertEqual(
                    fingerprint(self.root, entry),
                    expected,
                    "the fingerprint of the sample code must be the one that "
                    "every supported Python version computes",
                )

    def test_code_that_never_passed_its_manual_tests_is_reported(self) -> None:
        self.assertEqual(
            check(self.root),
            NEVER_PASSED,
            "guarded code without a proof of a pass must be reported",
        )

    def test_optional_code_is_checked_only_if_asked_for(self) -> None:
        self.guard(SEND | {"optional": True}, UPLOAD, SAVE, MEASURE, CHAT, CUDA, CPU)

        self.assertEqual(
            (check(self.root), check(self.root, optional=True)),
            (NEVER_PASSED[1:], NEVER_PASSED),
            "code whose entry says optional = true must be left out of the check, "
            "unless optional code is asked for",
        )

    def test_code_is_optional_only_if_its_entry_says_optional_true(self) -> None:
        self.guard(
            SEND | {"optional": False},
            UPLOAD | {"optional": "true"},
            SAVE | {"optional": 1},
            MEASURE,
            CHAT,
            CUDA,
            CPU,
        )

        self.assertEqual(
            check(self.root),
            NEVER_PASSED,
            "guarded code must be required, unless its entry says optional = true",
        )

    def test_code_guarded_after_the_last_pass_of_its_suite_has_never_passed(
        self,
    ) -> None:
        self.record_passes()
        added = {"suite": "one.py", "file": "src/pkg/alpha.py", "function": "unguarded"}
        passes_file(self.root).write_text(
            tomli_w.dumps(
                {"guarded": [SEND, UPLOAD, SAVE, MEASURE, CHAT, CUDA, CPU, added]}
            ),
            encoding="utf-8",
        )

        self.assertEqual(
            check(self.root),
            [NEVER.format("src/pkg/alpha.py: unguarded()", "one.py")],
            "code that a suite guards since its last pass has never passed it",
        )

    def test_the_recorded_fingerprint_is_compared_exactly(self) -> None:
        self.record_passes()

        for suite, code, change in [
            ("one.py", "src/pkg/alpha.py: send()", str.upper),
            ("one_more.py", "src/pkg/beta.py: measure()", lambda value: value[:-1]),
        ]:
            proof = self.proof(suite)
            proof["fingerprints"][code] = change(proof["fingerprints"][code])
            proof_file(self.root, suite).write_text(json.dumps(proof), encoding="utf-8")
            self.sign(suite)

        self.assertEqual(
            check(self.root),
            [CHANGED_SEND, CHANGED_MEASURE],
            "a fingerprint in a proof in other letter case, or only the start of it, "
            "is not the fingerprint of the code",
        )

    def test_a_proof_that_was_changed_after_it_was_signed_is_refused(self) -> None:
        self.record_passes()
        signed = proof_file(self.root, "one.py").read_text(encoding="utf-8")
        proof = self.proof("one.py")
        self.edit("alpha.py", "count=1", "count=3")
        # The proof made to match the changed code.
        proof["fingerprints"][ONE[0]] = fingerprint(self.root, SEND)

        for text in [
            json.dumps(proof, indent=2) + "\n",
            signed.replace("2026-01-02", "2026-01-03"),
            signed.replace(" ... ok", " ... FAIL", 1),
            signed + "\n",
        ]:
            with self.subTest(text=text):
                proof_file(self.root, "one.py").write_text(text, encoding="utf-8")

                self.assertEqual(
                    check(self.root),
                    refused(DOES_NOT_VERIFY),
                    "a proof that was changed after it was signed must be refused, "
                    "and only the proof of its own suite",
                )

    def test_a_proof_signed_by_a_key_that_is_not_allowed_is_refused(self) -> None:
        self.record_passes()
        self.sign("one.py", key="stranger")

        self.assertEqual(
            check(self.root),
            refused(NOT_ALLOWED),
            "only a signature by a key in tests/manual/allowed_signers counts",
        )

    def test_a_signature_that_cannot_be_read_is_refused(self) -> None:
        self.record_passes()
        signature = Path(f"{proof_file(self.root, 'one.py')}.sig")
        text = signature.read_text(encoding="utf-8")

        for damaged in ["garbage\n", text[: len(text) // 2]]:
            with self.subTest(damaged=damaged):
                signature.write_text(damaged, encoding="utf-8")

                self.assertEqual(
                    check(self.root),
                    refused(NOT_ALLOWED),
                    "a signature that ssh-keygen can't read must be refused, "
                    "and the refusal must say that it may be unreadable",
                )

    def test_a_key_allowed_only_for_other_signatures_is_refused(self) -> None:
        self.record_passes()
        self.sign("one_more.py", key="stranger")
        # The owner's key is allowed only for signatures of commits; the
        # stranger's key, which signed the proof of the other suite, for all.
        (self.root / "tests" / "manual" / "allowed_signers").write_text(
            f'owner@example.com namespaces="git" {self.public_key("owner")}\n'
            f"stranger@example.com {self.public_key('stranger')}\n",
            encoding="utf-8",
        )

        self.assertEqual(
            check(self.root),
            refused(DOES_NOT_VERIFY),
            "a key that tests/manual/allowed_signers allows only for other "
            "signatures, those of commits for example, must not count for a proof",
        )

    def test_a_signature_for_another_purpose_is_refused(self) -> None:
        self.record_passes()

        # The namespace of git's signatures of commits, and one that only
        # starts alike.
        for namespace in ["git", f"{NAMESPACE}es"]:
            with self.subTest(namespace=namespace):
                self.sign("one.py", namespace=namespace)

                self.assertEqual(
                    check(self.root),
                    refused(DOES_NOT_VERIFY),
                    "a signature that the key made for something else, a commit "
                    "for example, must not count as the signature of a proof",
                )

    def test_a_proof_without_its_signature_is_refused(self) -> None:
        self.record_passes()
        signature = Path(f"{proof_file(self.root, 'one.py')}.sig")
        signature.unlink()

        self.assertEqual(
            check(self.root),
            refused("tests/manual/proofs/one.json is not signed"),
            "a proof without a signature must be refused",
        )

        shutil.copy(f"{proof_file(self.root, 'one_more.py')}.sig", signature)

        self.assertEqual(
            check(self.root),
            refused(DOES_NOT_VERIFY),
            "the signature of another proof is not the signature of a proof",
        )

    def test_a_proof_of_another_suite_is_refused(self) -> None:
        self.record_passes()

        for ending in ["", ".sig"]:
            shutil.copy(
                f"{proof_file(self.root, 'one_more.py')}{ending}",
                f"{proof_file(self.root, 'one.py')}{ending}",
            )

        self.assertEqual(
            check(self.root),
            refused(
                "tests/manual/proofs/one.json is a proof of tests/manual/one_more.py"
            ),
            "the signed proof of a pass of one suite must not count for another",
        )

    def test_guarded_code_that_is_not_found_exactly_once_is_an_error(self) -> None:
        self.record_passes()
        second_match = '\n    match action:\n        case "upload":\n            pass\n'

        # For each change: the file, the old and the new text, and the error.
        changes = [
            (
                "alpha.py",
                "def send(",
                "def sent(",
                r"src/pkg/alpha\.py: send\(\) was found 0 times instead of once",
            ),
            (
                "alpha.py",
                "def send(",
                "async def send(",
                r"src/pkg/alpha\.py: send\(\) was found 0 times instead of once",
            ),
            (
                "alpha.py",
                "\n\ndef run",
                "\n\ndef send():\n    pass\n\n\ndef run",
                r"src/pkg/alpha\.py: send\(\) was found 2 times instead of once",
            ),
            (
                "alpha.py",
                'case "upload":',
                'case "uploads":',
                r'src/pkg/alpha\.py: case "upload" of run\(\) was found 0 times instead of once',
            ),
            (
                "alpha.py",
                "\n    return ready",
                second_match + "\n    return ready",
                r'src/pkg/alpha\.py: case "upload" of run\(\) was found 2 times instead of once',
            ),
            (
                "beta.py",
                'case "chat":',
                "case 'chat' | 'talk':",
                r'src/pkg/beta\.py: case "chat" of run\(\) was found 0 times instead of once',
            ),
            (
                "beta.py",
                "if device.is_cuda():",
                "if device.is_gpu():",
                r'src/pkg/beta\.py: "if device\.is_cuda\(\):" in clear\(\) was found 0 times instead of once',
            ),
            (
                "beta.py",
                "\n    return used",
                "\n    if device.is_cuda():\n        pass\n\n    return used",
                r'src/pkg/beta\.py: "if device\.is_cuda\(\):" in clear\(\) was found 2 times instead of once',
            ),
        ]

        for file, old, new, error in changes:
            with self.subTest(old=old, new=new):
                self.write_code()
                self.edit(file, old, new)

                with self.assertRaisesRegex(
                    LookupError,
                    error,
                    msg="guarded code that can't be found, or is found more than "
                    "once, must be an error and not a pass",
                ):
                    check(self.root)

        self.write_code()

        with self.assertRaisesRegex(
            LookupError,
            r'src/pkg/beta\.py: case "3" of run\(\) was found 0 times instead of once',
            msg="the case for a number is not the case for the string of its digits",
        ):
            fingerprint(self.root, CHAT | {"case": "3"})

    def test_a_proof_is_written_for_the_code_of_the_suite_that_ran(self) -> None:
        guarded = passes_file(self.root).read_bytes()
        report = io.StringIO()

        with contextlib.redirect_stderr(report):
            passed = run_and_record(
                self.root,
                "one_more.py",
                sample_suite("every test passes"),
                "2026-03-04",
                "2" * 40,
                MACHINE,
            )

        self.assertIs(passed, True, "a suite of which every test passed has passed")
        proof = self.proof("one_more.py")
        results = proof.pop("results")
        self.assertEqual(
            proof,
            {
                "suite": "one_more.py",
                "commit": "2" * 40,
                "date": "2026-03-04",
                "fingerprints": {
                    'src/pkg/alpha.py: case "save" of run()': FINGERPRINTS[2][1],
                    "src/pkg/beta.py: measure()": FINGERPRINTS[3][1],
                    'src/pkg/beta.py: case "chat" of run()': FINGERPRINTS[4][1],
                    'src/pkg/beta.py: "if device.is_cpu() and used:" in clear()': (
                        FINGERPRINTS[6][1]
                    ),
                },
                "environment": MACHINE,
            },
            "a proof must name the suite, the commit and the date, and hold the "
            "fingerprints of the code that the suite guards, and of no other code",
        )
        self.assertEqual(
            results[:2] + results[3:],
            [
                f"test_first ({__name__}.SampleSuite.test_first) ... ok",
                f"test_second ({__name__}.SampleSuite.test_second) ... ok",
                "OK",
            ],
            "a proof must hold the report of the tests",
        )
        self.assertRegex(
            results[2],
            r"^Ran 2 tests in \d+\.\d{3}s$",
            "a proof must hold the number of tests that ran",
        )
        self.assertEqual(
            [line for line in report.getvalue().splitlines() if line.strip("-")],
            results,
            "the report of the tests must still be shown",
        )
        self.assertEqual(
            list(self.proofs()),
            ["one_more.json"],
            "a pass must write the proof of its own suite, and no signature",
        )
        self.assertEqual(
            passes_file(self.root).read_bytes(),
            guarded,
            "a pass must not change the list of the guarded code",
        )

    def test_a_new_pass_replaces_the_one_recorded_before(self) -> None:
        self.record_passes()
        self.edit("alpha.py", "count=1", "count=3")
        self.edit("beta.py", "device * 2", "device + 2")

        run_suite(self.root, "every test passes", "one.py", "2026-05-06", "3" * 40)
        unsigned = refused("tests/manual/proofs/one.json is not signed")

        self.assertEqual(
            check(self.root),
            unsigned[:2] + [CHANGED_MEASURE] + unsigned[2:],
            "the signature of the proof before must not be taken for one of the "
            "new proof, and the proof of the other suite must still count",
        )

        self.sign("one.py")

        self.assertEqual(
            check(self.root),
            [CHANGED_MEASURE],
            "after a new pass of a suite, the code it guards is no longer reported, "
            "and the code of other suites still is",
        )
        self.assertEqual(
            [
                (self.proof(suite)["date"], self.proof(suite)["commit"])
                for suite in ["one.py", "one_more.py"]
            ],
            [("2026-05-06", "3" * 40), ("2026-03-04", "2" * 40)],
            "a new pass must replace the proof of its own suite only",
        )

    def test_nothing_is_recorded_unless_every_test_ran_and_passed(self) -> None:
        self.record_passes()
        self.edit("alpha.py", "count=1", "count=3")
        before = self.proofs()
        folder = proof_file(self.root, "one.py").parent

        for outcome in SUITES:
            if outcome in ("every test passes", "the only test passes"):
                continue

            with self.subTest(outcome=outcome):
                # What one sample suite recorded must not fail the others.
                shutil.rmtree(folder)
                folder.mkdir()

                for name, data in before.items():
                    (folder / name).write_bytes(data)

                passed = run_suite(self.root, outcome, "one.py", "2026-05-06", "3" * 40)

                self.assertIs(
                    passed,
                    False,
                    "a suite has only passed if all its tests ran and passed",
                )
                self.assertEqual(
                    self.proofs(),
                    before,
                    "a suite that has not passed must not write or remove anything",
                )

    def isolate_git(self) -> None:
        """
        Makes git take no configuration of the user or the machine, which may
        name another signing key, until the test ends. Nor does it take the
        repository or the configuration that variables of the caller name: git
        rebase -x and git hooks set GIT_DIR, for example, which git takes over
        the folder it runs in.
        """

        self.addCleanup(restore_environment, dict(os.environ))

        for name in [name for name in os.environ if name.startswith("GIT_")]:
            del os.environ[name]

        os.environ["HOME"] = str(self.keys)
        os.environ["GIT_CONFIG_GLOBAL"] = os.devnull
        os.environ["GIT_CONFIG_NOSYSTEM"] = "1"

    def make_checkout(self, key: str | None) -> str:
        """
        Makes the sample project a git checkout with a commit, guarded by the
        suite one.py alone, and returns the commit. Git takes the given signing
        key, if any, and nothing else that could name another one.
        """

        self.isolate_git()
        passes_file(self.root).write_text(
            tomli_w.dumps({"guarded": [SEND, UPLOAD, CUDA]}), encoding="utf-8"
        )
        git = ["git", "-C", str(self.root)]
        subprocess.run([*git, "init", "-q"], check=True)

        if key is not None:
            subprocess.run([*git, "config", "user.signingkey", key], check=True)

        subprocess.run(
            [*git, "-c", "user.name=Tester", "-c", "user.email=tester@example.com"]
            + ["-c", "commit.gpgsign=false", "commit", "-q", "--allow-empty"]
            + ["-m", "Sample"],
            check=True,
        )

        return subprocess.run(
            [*git, "rev-parse", "HEAD"],
            stdout=subprocess.PIPE,
            encoding="utf-8",
            check=True,
        ).stdout.strip()

    def run_main(self, outcome: str, arguments: list[str]) -> tuple[int, str]:
        """Runs a sample suite as one.py from the command line."""

        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            with contextlib.redirect_stderr(io.StringIO()):
                status = main(self.root, "one.py", sample_suite(outcome), arguments)

        return status, output.getvalue()

    def test_a_pass_is_signed_with_the_key_that_git_names(self) -> None:
        # Runs after the environment is restored.
        self.addCleanup(time.tzset)
        # As git takes it, the path is in the home folder: that of the keys here.
        commit = self.make_checkout("~/owner")
        # A time zone in which it is another day than in UTC.
        hour = datetime.now(UTC).hour
        os.environ["TZ"] = "<-12>+12" if hour < 12 else "<+14>-14"
        time.tzset()
        before = datetime.now(UTC).date().isoformat()
        result = self.run_main("every test passes", [])
        after = datetime.now(UTC).date().isoformat()

        self.assertEqual(
            result,
            (0, SIGNED),
            "a pass must be signed with the key of git config user.signingkey",
        )
        self.assertEqual(check(self.root), [], "the signed proof must be valid")
        self.assertEqual(
            self.proof("one.py")["commit"],
            commit,
            "the proof must name the commit that is checked out",
        )
        self.assertIn(
            self.proof("one.py")["date"],
            {before, after},
            "the proof must name the date of the pass in UTC",
        )

    def test_git_variables_of_the_caller_name_no_other_repository(self) -> None:
        self.isolate_git()
        # Another repository, which variables of the caller name, as git rebase
        # -x and git hooks name the repository that they run in.
        other = Path(self.enterContext(tempfile.TemporaryDirectory()))
        subprocess.run(["git", "init", "-q", str(other)], check=True)
        before = contents(other)
        os.environ["GIT_DIR"] = str(other / ".git")
        os.environ["GIT_CONFIG_PARAMETERS"] = (
            f"'user.signingkey'='{self.keys / 'stranger'}'"
        )
        self.make_checkout(str(self.keys / "owner"))
        result = self.run_main("every test passes", [])

        self.assertEqual(
            contents(other),
            before,
            "the tests must not change a repository that the caller's git "
            "variables name",
        )
        self.assertEqual(result, (0, SIGNED), "a pass must be signed")
        self.assertEqual(
            check(self.root),
            [],
            "a pass must be signed with the key of the sample checkout, not with "
            "one that the caller's git variables name",
        )

    def test_a_pass_is_signed_with_the_key_it_is_given(self) -> None:
        self.make_checkout(str(self.keys / "stranger"))
        result = self.run_main("every test passes", ["--key", str(self.keys / "owner")])

        self.assertEqual(result, (0, SIGNED), "a pass must be signed")
        self.assertEqual(
            check(self.root),
            [],
            "a pass must be signed with the key given, not with the one git names",
        )

    def test_without_a_key_the_suite_says_how_to_sign_its_proof(self) -> None:
        self.make_checkout(None)
        result = self.run_main("every test passes", [])

        self.assertEqual(
            result,
            (
                1,
                "The tests passed, but tests/manual/proofs/one.json is not signed: "
                "no key was given, and git config user.signingkey names none"
                + HOW_TO_SIGN.format(self.root),
            ),
            "without a key, the suite must fail and say how to sign the proof",
        )
        self.assertEqual(
            check(self.root),
            refused("tests/manual/proofs/one.json is not signed"),
            "a proof that is not signed must not count",
        )

        command = shlex.split(result[1].splitlines()[-1])
        command[command.index("<key>")] = str(self.keys / "owner")
        subprocess.run(command, cwd=self.root, capture_output=True, check=True)

        self.assertEqual(
            check(self.root),
            [],
            "the command that the suite shows must sign the proof",
        )

    def test_a_key_that_fails_to_sign_leaves_the_proof_unsigned(self) -> None:
        self.make_checkout(str(self.keys / "owner"))
        status, output = self.run_main(
            "every test passes", ["--key", str(self.keys / "missing")]
        )
        reason, _, instructions = output.partition("\n\nSign it")
        start = (
            "The tests passed, but tests/manual/proofs/one.json is not signed: "
            "ssh-keygen failed:\n\n"
        )

        self.assertEqual(status, 1, "a suite whose proof isn't signed must fail")
        self.assertRegex(
            reason,
            f"^{re.escape(start)}\\S",
            "the suite must show why ssh-keygen could not sign the proof",
        )
        self.assertEqual(
            "\n\nSign it" + instructions,
            HOW_TO_SIGN.format(self.root),
            "the suite must say how to sign the proof",
        )
        self.assertEqual(
            check(self.root),
            refused("tests/manual/proofs/one.json is not signed"),
            "a proof that is not signed must not count",
        )

    def test_a_suite_that_fails_writes_no_proof(self) -> None:
        self.make_checkout(str(self.keys / "owner"))

        self.assertEqual(
            self.run_main("the first test fails", []),
            (1, ""),
            "a suite that fails must fail, without signing anything",
        )
        self.assertFalse(
            proof_file(self.root, "one.py").parent.exists(),
            "a suite that fails must not write a proof",
        )

    def test_gpu_details_are_in_the_proof_only_if_asked_for(self) -> None:
        self.make_checkout(str(self.keys / "owner"))

        for arguments, machine in [
            ([], CPU_MACHINE),
            (["--gpu-details"], CPU_MACHINE | {"gpus": [], "driver": None}),
        ]:
            with self.subTest(arguments=arguments):
                status, _ = self.run_main("every test passes", arguments)

                self.assertEqual(
                    (status, self.proof("one.py")["environment"]),
                    (0, machine),
                    "a proof must hold only the Python version, the CUDA version of "
                    "PyTorch and the number of GPUs, unless the names of the GPUs "
                    "and their driver version are asked for",
                )

    def test_the_proofs_can_be_checked_from_the_command_line(self) -> None:
        shutil.copy(ROOT / "tests" / "manual_passes.py", self.root / "tests")
        script = [sys.executable, str(self.root / "tests" / "manual_passes.py")]
        never = subprocess.run(
            script, capture_output=True, encoding="utf-8", check=False
        )
        self.record_passes()
        passed = subprocess.run(
            script, capture_output=True, encoding="utf-8", check=False
        )

        self.assertEqual(
            (never.returncode, never.stdout),
            (1, "\n".join(NEVER_PASSED) + "\n"),
            "the check must fail with the problems of the proofs of its checkout",
        )
        self.assertEqual(
            (passed.returncode, passed.stdout),
            (0, "Every piece of guarded code has a signed manual pass.\n"),
            "the check must pass if every proof is valid",
        )

    def test_the_command_line_lists_optional_code_without_failing(self) -> None:
        shutil.copy(ROOT / "tests" / "manual_passes.py", self.root / "tests")
        script = [sys.executable, str(self.root / "tests" / "manual_passes.py")]
        self.guard(SEND | {"optional": True}, UPLOAD, SAVE, MEASURE, CHAT, CUDA, CPU)
        never = subprocess.run(
            script, capture_output=True, encoding="utf-8", check=False
        )
        self.record_passes()
        self.edit("alpha.py", "count=1", "count=3")
        changed = subprocess.run(
            script, capture_output=True, encoding="utf-8", check=False
        )

        self.assertEqual(
            (never.returncode, never.stdout),
            (1, "\n".join([*NEVER_PASSED[1:], f"Optional: {NEVER_PASSED[0]}"]) + "\n"),
            "the check must list the problems of optional code after the others, "
            "each once, and fail for the others",
        )
        self.assertEqual(
            (changed.returncode, changed.stdout),
            (0, f"Optional: {CHANGED_SEND}\n"),
            "the check must list the problems of optional code, but not fail for them",
        )


class InstalledCodeTests(unittest.TestCase):
    def test_manual_tests_must_run_the_code_of_their_checkout(self) -> None:
        directory = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        root = directory / "checkout"
        (root / "src" / "heretic").mkdir(parents=True)
        (directory / "link").symlink_to(root, target_is_directory=True)

        # For each folder that Heretic is imported from:
        # whether it is the code of the checkout.
        folders = [
            (root / "src" / "heretic", True),
            # The same folder, reached through a link.
            (directory / "link" / "src" / "heretic", True),
            # The code of another checkout.
            (directory / "other" / "src" / "heretic", False),
            # Folders of the checkout that are not its src folder: one whose name
            # starts alike, and a copy of the code that is installed in the environment.
            (root / "src-copy" / "heretic", False),
            (root / ".venv" / "lib" / "site-packages" / "heretic", False),
        ]

        for folder, accepted in folders:
            with self.subTest(folder=folder):
                refusal = ""

                try:
                    require_checkout(root, folder)
                except RuntimeError as error:
                    refusal = str(error)

                self.assertEqual(
                    refusal,
                    ""
                    if accepted
                    else f"Heretic is imported from {folder}, which is not the code in "
                    f"{root / 'src'} that the manual tests are for: run them as their "
                    "first lines say, in their own checkout",
                    "manual tests must refuse to run unless the Heretic of their "
                    "environment is the code in the src folder of their checkout, "
                    "because a pass is recorded for that code",
                )


class GuardedCodeTests(unittest.TestCase):
    def test_passes_file_lists_the_guarded_code(self) -> None:
        entries = tomllib.loads(passes_file(ROOT).read_text(encoding="utf-8"))[
            "guarded"
        ]

        self.assertEqual(
            entries,
            GUARDED,
            "tests/manual/passes.toml must list exactly the code that only "
            "a manual test suite can test, and nothing else: the passes are "
            "in tests/manual/proofs",
        )

        for entry in entries:
            with self.subTest(entry=entry):
                self.assertRegex(
                    fingerprint(ROOT, entry),
                    "^[0-9a-f]{64}$",
                    "the guarded code must be found in the source",
                )
                self.assertTrue(
                    (ROOT / "tests" / "manual" / entry["suite"]).is_file(),
                    "the manual test suite of the guarded code must exist",
                )


if __name__ == "__main__":
    unittest.main()
