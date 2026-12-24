# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import contextlib
import io
import tempfile
import textwrap
import tomllib
import unittest
from pathlib import Path
from typing import Any

import tomli_w
from manual_passes import (
    HEADER,
    check,
    fingerprint,
    passes_file,
    require_checkout,
    run_and_record,
)

ROOT = Path(__file__).resolve().parent.parent

# The code that only a manual test suite can test. Adding or removing an entry
# of tests/manual/passes.toml is a deliberate change of this list. Code that
# only the upload calls but that doesn't need the Hub (get_readme_intro and the
# generate_... functions of utils.py) is not in it: automated tests can run it.
# Of the code for GPUs, only that for NVIDIA GPUs is in it: no GPU of another
# vendor is at hand to run a manual test suite on.
GUARDED = [
    {
        "suite": "hf_upload.py",
        "file": "src/heretic/main.py",
        "function": "run",
        "case": "upload",
    },
    {
        "suite": "hf_upload.py",
        "file": "src/heretic/utils.py",
        "function": "upload_reproduce_folder",
    },
    {
        "suite": "hf_upload.py",
        "file": "src/heretic/utils.py",
        "function": "create_reproduce_folder",
    },
    {
        "suite": "hf_upload.py",
        "file": "src/heretic/reproduce.py",
        "function": "collect_reproducibles",
    },
    {
        "suite": "gpu.py",
        "file": "src/heretic/system.py",
        "function": "empty_cache",
        "if": "torch.cuda.is_available()",
    },
    {
        "suite": "gpu.py",
        "file": "src/heretic/system.py",
        "function": "get_nvidia_driver_version",
    },
    {
        "suite": "gpu.py",
        "file": "src/heretic/system.py",
        "function": "get_accelerator_info_dict",
        "if": "torch.cuda.is_available()",
    },
    {
        "suite": "gpu.py",
        "file": "src/heretic/utils.py",
        "function": "print_memory_usage",
        "if": "torch.cuda.is_available()",
    },
    {
        "suite": "gpu.py",
        "file": "src/heretic/utils.py",
        "function": "generate_reproduce_readme",
        "if": "torch.cuda.is_available()",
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


def run_suite(root: Path, outcome: str, suite: str, date: str, commit: str) -> bool:
    tests = type("SampleSuite", (unittest.TestCase,), SUITES[outcome])

    # Keeps the report of the sample suite out of the report of these tests.
    with contextlib.redirect_stderr(io.StringIO()):
        return run_and_record(root, suite, tests, date, commit)


class ManualPassesTests(unittest.TestCase):
    root: Path

    def setUp(self) -> None:
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        (self.root / "src" / "pkg").mkdir(parents=True)
        self.write_code()
        passes_file(self.root).parent.mkdir(parents=True)
        passes_file(self.root).write_text(
            tomli_w.dumps({"guarded": [SEND, UPLOAD, SAVE, MEASURE, CHAT, CUDA, CPU]}),
            encoding="utf-8",
        )

    def write_code(self) -> None:
        (self.root / "src" / "pkg" / "alpha.py").write_text(ALPHA, encoding="utf-8")
        (self.root / "src" / "pkg" / "beta.py").write_text(BETA, encoding="utf-8")

    def record_passes(self) -> None:
        run_suite(self.root, "every test passes", "one.py", "2026-01-02", "1" * 40)
        run_suite(
            self.root, "the only test passes", "one_more.py", "2026-03-04", "2" * 40
        )

    def edit(self, file: str, old: str, new: str) -> None:
        path = self.root / "src" / "pkg" / file
        text = path.read_text(encoding="utf-8")
        self.assertEqual(text.count(old), 1, f"{old!r} must be in {file} once")
        path.write_text(text.replace(old, new), encoding="utf-8")

    def entries(self) -> list[dict[str, str]]:
        return tomllib.loads(passes_file(self.root).read_text(encoding="utf-8"))[
            "guarded"
        ]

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
            [
                NEVER.format("src/pkg/alpha.py: send()", "one.py"),
                NEVER.format('src/pkg/alpha.py: case "upload" of run()', "one.py"),
                NEVER.format('src/pkg/alpha.py: case "save" of run()', "one_more.py"),
                NEVER.format("src/pkg/beta.py: measure()", "one_more.py"),
                NEVER.format('src/pkg/beta.py: case "chat" of run()', "one_more.py"),
                NEVER.format(
                    'src/pkg/beta.py: "if device.is_cuda():" in clear()', "one.py"
                ),
                NEVER.format(
                    'src/pkg/beta.py: "if device.is_cpu() and used:" in clear()',
                    "one_more.py",
                ),
            ],
            "guarded code without a recorded pass must be reported",
        )

    def test_the_recorded_fingerprint_is_compared_exactly(self) -> None:
        self.record_passes()
        entries = self.entries()
        entries[0]["fingerprint"] = entries[0]["fingerprint"].upper()
        entries[3]["fingerprint"] = entries[3]["fingerprint"][:-1]
        passes_file(self.root).write_text(
            tomli_w.dumps({"guarded": entries}), encoding="utf-8"
        )

        self.assertEqual(
            check(self.root),
            [CHANGED_SEND, CHANGED_MEASURE],
            "a recorded fingerprint in other letter case, or only the start of it, "
            "is not the fingerprint of the code",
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

    def test_a_pass_is_recorded_for_the_code_of_the_suite_that_ran(self) -> None:
        passed = run_suite(
            self.root, "every test passes", "one_more.py", "2026-03-04", "2" * 40
        )

        self.assertIs(passed, True, "a suite of which every test passed has passed")
        recorded = {"date": "2026-03-04", "commit": "2" * 40}
        self.assertEqual(
            self.entries(),
            [
                SEND,
                UPLOAD,
                SAVE | {"fingerprint": FINGERPRINTS[2][1]} | recorded,
                MEASURE | {"fingerprint": FINGERPRINTS[3][1]} | recorded,
                CHAT | {"fingerprint": FINGERPRINTS[4][1]} | recorded,
                CUDA,
                CPU | {"fingerprint": FINGERPRINTS[6][1]} | recorded,
            ],
            "a pass must be recorded with the fingerprint of the code, the date and "
            "the commit, and only for the code that the suite guards",
        )
        self.assertTrue(
            passes_file(self.root).read_text(encoding="utf-8").startswith(HEADER),
            "the file must start with the explanation of what it is",
        )

    def test_a_new_pass_replaces_the_one_recorded_before(self) -> None:
        self.record_passes()
        self.edit("alpha.py", "count=1", "count=3")
        self.edit("beta.py", "device * 2", "device + 2")

        run_suite(self.root, "every test passes", "one.py", "2026-05-06", "3" * 40)

        self.assertEqual(
            check(self.root),
            [CHANGED_MEASURE],
            "after a new pass of a suite, the code it guards is no longer reported, "
            "and the code of other suites still is",
        )
        self.assertEqual(
            [(entry["date"], entry["commit"]) for entry in self.entries()],
            [("2026-05-06", "3" * 40)] * 2
            + [("2026-03-04", "2" * 40)] * 3
            + [("2026-05-06", "3" * 40), ("2026-03-04", "2" * 40)],
            "a new pass must replace the date and the commit of its suite only",
        )
        self.assertEqual(
            passes_file(self.root).read_text(encoding="utf-8").count(HEADER),
            1,
            "the explanation must be at the top of the file once",
        )

    def test_nothing_is_recorded_unless_every_test_ran_and_passed(self) -> None:
        self.record_passes()
        self.edit("alpha.py", "count=1", "count=3")
        before = passes_file(self.root).read_bytes()

        for outcome in SUITES:
            if outcome in ("every test passes", "the only test passes"):
                continue

            with self.subTest(outcome=outcome):
                # What one sample suite recorded must not fail the others.
                passes_file(self.root).write_bytes(before)
                passed = run_suite(self.root, outcome, "one.py", "2026-05-06", "3" * 40)

                self.assertIs(
                    passed,
                    False,
                    "a suite has only passed if all its tests ran and passed",
                )
                self.assertEqual(
                    passes_file(self.root).read_bytes(),
                    before,
                    "a suite that has not passed must not record anything",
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
        text = passes_file(ROOT).read_text(encoding="utf-8")
        entries = tomllib.loads(text)["guarded"]
        recorded = ("fingerprint", "date", "commit")

        self.assertEqual(
            [
                {key: value for key, value in entry.items() if key not in recorded}
                for entry in entries
            ],
            GUARDED,
            "tests/manual/passes.toml must list exactly the code that only "
            "a manual test suite can test",
        )
        self.assertEqual(
            text,
            HEADER + tomli_w.dumps({"guarded": entries}),
            "tests/manual/passes.toml must be as the manual test suites write it",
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

    def test_guarded_code_has_not_changed_since_its_last_manual_pass(self) -> None:
        self.assertEqual(
            check(ROOT),
            [],
            "code that only a manual test suite can test must be the code that "
            "last passed that suite: run the suite as its first lines say, and "
            "commit the tests/manual/passes.toml that it updates",
        )


if __name__ == "__main__":
    unittest.main()
