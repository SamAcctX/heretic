# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

# Some of Heretic's code can't be run by the automated tests: uploading a model,
# for example, needs a Hugging Face account. Such code is tested by the suites in
# tests/manual, which a person runs. tests/manual/passes.toml lists that code.
# When a suite passes, it writes a proof of the pass to tests/manual/proofs, with
# a fingerprint of each piece of code that it guards, and the person who ran it
# signs the proof with their SSH key. The code that passed is the code of the
# working tree at that time, which may not have been committed yet. The automated
# tests fail unless the code has the fingerprint of a proof whose signature
# verifies against tests/manual/allowed_signers (see
# tests/test_manual_passes_recorded.py), which means that its suite has to be run
# again. Code that passes.toml marks optional is listed, but doesn't make them
# fail. A reviewer checks the proofs against the code of a change with:
#
#     uv run tests/manual_passes.py

import argparse
import ast
import hashlib
import io
import json
import platform
import subprocess
import sys
import tokenize
import tomllib
import unittest
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# What the signature of a proof is for, so that no other file that the same key
# signed, a commit for example, passes for a proof.
NAMESPACE = "heretic-manual-pass"


def passes_file(root: Path) -> Path:
    return root / "tests" / "manual" / "passes.toml"


def read_passes(root: Path) -> dict[str, list[dict[str, Any]]]:
    return tomllib.loads(passes_file(root).read_text(encoding="utf-8"))


def describe(entry: dict[str, Any]) -> str:
    if "case" in entry:
        return f'{entry["file"]}: case "{entry["case"]}" of {entry["function"]}()'

    if "if" in entry:
        return f'{entry["file"]}: "if {entry["if"]}:" in {entry["function"]}()'

    return f"{entry['file']}: {entry['function']}()"


def is_case(node: ast.AST, value: str) -> bool:
    """Returns whether the node is the case of a match statement for a string."""

    match node:
        case ast.match_case(pattern=ast.MatchValue(value=ast.Constant(value=found))):
            return found == value
        case _:
            return False


def fingerprint(root: Path, entry: dict[str, Any]) -> str:
    """
    Returns a hash of the tokens of a function, of a single case of a match
    statement in that function, or of a single if statement in it without its
    elif and else branches. It doesn't change with comments, blank lines,
    line breaks inside brackets, the spaces between tokens, or the Python version.
    Every other change of a token changes it, also one that leaves the meaning
    as it is: other quotes around a string, or a comma after the last argument.
    """

    source = (root / entry["file"]).read_text(encoding="utf-8")

    # Only a function at the top level of the file can be guarded: a method,
    # a nested function or a class of the same name is other code. An async
    # function is not found, which is an error.
    nodes: list[ast.AST] = [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name == entry["function"]
    ]

    if "case" in entry:
        nodes = [
            case
            for node in nodes
            for case in ast.walk(node)
            if is_case(case, entry["case"])
        ]
    elif "if" in entry:
        # The condition as ast.unparse writes it, so that a line break or
        # other spaces in the condition don't make it another one.
        nodes = [
            branch
            for node in nodes
            for branch in ast.walk(node)
            if isinstance(branch, ast.If) and ast.unparse(branch.test) == entry["if"]
        ]

    if len(nodes) != 1:
        raise LookupError(
            f"{describe(entry)} was found {len(nodes)} times instead of once"
        )

    # The lines of the code, including those of a function's decorators. Those
    # of an if statement are its first line and its body, without the elif or
    # else that follows.
    code = nodes[0]
    parts: list[ast.AST] = [code]
    rows: set[int] = set()

    if isinstance(code, ast.If):
        parts = [*code.body]
        rows = {code.lineno}

    rows |= {
        row
        for part in parts
        for node in ast.walk(part)
        for row in (getattr(node, "lineno", None), getattr(node, "end_lineno", None))
        if row is not None
    }

    lines = io.StringIO(source).readlines()
    tokens: list[str] = []
    # Up to Python 3.11, an f-string is a single token. Later versions split it
    # into its parts, which are put together again here. An f-string can
    # contain others: the depth says how many have started and not ended.
    depth = 0
    start = (0, 0)

    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        kind = tokenize.tok_name[token.type]
        row = token.start[0]

        # Comments and line breaks inside brackets are not code. A change of
        # indentation in front of the first line is the end of the code before it.
        if (
            not min(rows) <= row <= max(rows)
            or kind in ("COMMENT", "NL")
            or (kind in ("INDENT", "DEDENT") and row == min(rows))
        ):
            continue

        if kind.endswith("STRING_START"):
            if depth == 0:
                start = token.start

            depth += 1
        elif kind.endswith("STRING_END"):
            depth -= 1

            if depth == 0:
                text = lines[start[0] - 1 : token.end[0]]
                text[-1] = text[-1][: token.end[1]]
                text[0] = text[0][start[1] :]
                tokens.append("".join(text))
        elif depth == 0:
            # The text of an indentation depends on how deep the code is
            # nested in other code, so only its presence counts.
            tokens.append(kind if kind == "INDENT" else token.string)

    return hashlib.sha256("\0".join(tokens).encode()).hexdigest()


def proof_file(root: Path, suite: str) -> Path:
    return root / "tests" / "manual" / "proofs" / f"{Path(suite).stem}.json"


def read_proof(root: Path, suite: str) -> dict[str, Any] | str | None:
    """
    Returns the proof of the last pass of a manual test suite, None if there is
    none, or why it isn't valid.
    """

    path = proof_file(root, suite)
    name = path.relative_to(root).as_posix()
    signature = Path(f"{path}.sig")
    signers = root / "tests" / "manual" / "allowed_signers"

    if not path.is_file():
        return None

    if not signature.is_file():
        return f"{name} is not signed"

    # Which of the allowed signers has the key of the signature. This doesn't
    # check the signature: the verification below does.
    found = subprocess.run(
        ["ssh-keygen", "-Y", "find-principals", "-f", signers, "-s", signature],
        capture_output=True,
        encoding="utf-8",
        check=False,
    )

    if found.returncode != 0:
        return (
            f"{name} is not signed by a key in tests/manual/allowed_signers, "
            "or its signature can't be read"
        )

    with path.open("rb") as data:
        verified = subprocess.run(
            [
                "ssh-keygen",
                "-Y",
                "verify",
                "-f",
                signers,
                "-I",
                found.stdout.partition("\n")[0],
                "-n",
                NAMESPACE,
                "-s",
                signature,
            ],
            stdin=data,
            capture_output=True,
            check=False,
        )

    if verified.returncode != 0:
        return (
            f"the signature of {name} does not verify: the file was changed "
            "after it was signed, or the signature is not one of a proof"
        )

    proof = json.loads(path.read_text(encoding="utf-8"))

    if proof["suite"] != suite:
        return f"{name} is a proof of tests/manual/{proof['suite']}"

    return proof


def check(root: Path, optional: bool = False) -> list[str]:
    """
    Returns a message for each piece of guarded code that has changed since
    the last pass of its manual test suite, that has never passed it, or whose
    proof of a pass isn't valid. A piece whose entry says optional = true only
    if optional is true.
    """

    problems = []
    entries = [
        entry
        for entry in read_passes(root)["guarded"]
        if optional or entry.get("optional") is not True
    ]
    proofs = {
        suite: read_proof(root, suite)
        for suite in {entry["suite"] for entry in entries}
    }

    for entry in entries:
        code = describe(entry)
        suite = f"tests/manual/{entry['suite']}"
        proof = proofs[entry["suite"]]

        if isinstance(proof, str):
            problems.append(f"{code} has no valid manual pass: {proof}")
        elif proof is None or code not in proof["fingerprints"]:
            problems.append(f"{code} has never passed its manual tests: run {suite}")
        elif fingerprint(root, entry) != proof["fingerprints"].get(code):
            problems.append(
                f"{code} changed since the last manual pass "
                f"on {proof['date']}: run {suite}"
            )

    return problems


def require_checkout(root: Path, package: Path) -> None:
    """
    Raises an error unless the folder that Heretic is imported from is in the
    src folder of the checkout, whose path must be a resolved one. A pass is
    recorded for that code, so it must be the code that the manual tests run.
    """

    if not package.resolve().is_relative_to(root / "src"):
        raise RuntimeError(
            f"Heretic is imported from {package}, which is not the code in "
            f"{root / 'src'} that the manual tests are for: run them as their "
            "first lines say, in their own checkout"
        )


def environment(gpu_details: bool) -> dict[str, Any]:
    """
    Returns what the proof of a pass says about the machine that the suite ran
    on. The names of the GPUs and the version of their driver only if asked for:
    a proof is published, and they tell something about the person who ran it.
    """

    # Imported here, so that checking the proofs doesn't wait for it.
    import torch

    count = torch.cuda.device_count()
    summary: dict[str, Any] = {
        "python": platform.python_version(),
        "torch_cuda": torch.version.cuda,
        "cuda_devices": count,
    }

    if gpu_details:
        from heretic.system import get_nvidia_driver_version

        summary["gpus"] = [torch.cuda.get_device_name(index) for index in range(count)]
        # Without a GPU that CUDA sees, nvidia-smi is not asked: the GPUs it
        # reports, if any, are not the ones that the tests ran on.
        summary["driver"] = get_nvidia_driver_version() if count else None

    return summary


class Tee(io.StringIO):
    """Keeps what is written to it, and writes it to standard error as well."""

    def write(self, s: str, /) -> int:
        sys.stderr.write(s)
        return super().write(s)


def run_and_record(
    root: Path,
    suite: str,
    tests: type[unittest.TestCase],
    date: str,
    commit: str,
    environment: dict[str, Any],
) -> bool:
    """
    Runs the tests of a manual test suite. Only if all of them ran and passed,
    writes the proof of the pass, with the fingerprints that the code guarded
    by the suite has now. The proof has yet to be signed. Returns whether that
    was the case.
    """

    output = Tee()
    result = unittest.TextTestRunner(stream=output, verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(tests)
    )
    passed = (
        result.wasSuccessful()
        and result.testsRun > 0
        and not result.skipped
        and not result.expectedFailures
    )

    if passed:
        proof = {
            "suite": suite,
            "commit": commit,
            "date": date,
            "fingerprints": {
                describe(entry): fingerprint(root, entry)
                for entry in read_passes(root)["guarded"]
                if entry["suite"] == suite
            },
            # The report of the tests without its blank lines and lines of dashes.
            "results": [
                line for line in output.getvalue().splitlines() if line.strip("-")
            ],
            "environment": environment,
        }
        path = proof_file(root, suite)
        path.parent.mkdir(exist_ok=True)
        # The signature of the proof before must not be taken for one of this
        # proof, and ssh-keygen would ask whether to replace it.
        Path(f"{path}.sig").unlink(missing_ok=True)
        path.write_text(json.dumps(proof, indent=2) + "\n", encoding="utf-8")

    return passed


def main(
    root: Path,
    suite: str,
    tests: type[unittest.TestCase],
    arguments: list[str] | None = None,
) -> int:
    """
    Runs a manual test suite from the command line. If it passes, writes the
    proof of the pass and signs it. Returns the exit status.
    """

    path = proof_file(root, suite)
    name = path.relative_to(root).as_posix()
    parser = argparse.ArgumentParser(
        description=f"Runs the manual tests of tests/manual/{suite}. If all of them "
        f"pass, writes the proof of the pass to {name} and signs it."
    )
    parser.add_argument(
        "--key",
        help="the SSH key to sign the proof with "
        "(default: the one that git config user.signingkey names)",
    )
    parser.add_argument(
        "--gpu-details",
        action="store_true",
        help="put the names of the GPUs and the version of their driver in the "
        "proof, which is published with the change",
    )
    options = parser.parse_args(arguments)

    # Asked for before the tests, so that a pass is not lost over it.
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        check=True,
    ).stdout.strip()
    key = (
        options.key
        # As git takes it: a path that starts with ~/ is in the home folder.
        or subprocess.run(
            ["git", "config", "--path", "user.signingkey"],
            cwd=root,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            check=False,
        ).stdout.strip()
    )

    if not run_and_record(
        root,
        suite,
        tests,
        datetime.now(UTC).date().isoformat(),
        commit,
        environment(options.gpu_details),
    ):
        return 1

    if not key:
        reason = "no key was given, and git config user.signingkey names none"
    else:
        signed = subprocess.run(
            ["ssh-keygen", "-Y", "sign", "-n", NAMESPACE, "-f", key, name],
            cwd=root,
            capture_output=True,
            encoding="utf-8",
            check=False,
        )

        if signed.returncode == 0:
            print(f"The pass is proven by {name} and {name}.sig: commit both.")
            return 0

        reason = f"ssh-keygen failed:\n\n{signed.stderr.strip()}"

    print(
        f"The tests passed, but {name} is not signed: {reason}\n\n"
        f"Sign it with your SSH key, in {root}, and commit it and {name}.sig:\n\n"
        f"    ssh-keygen -Y sign -n {NAMESPACE} -f <key> {name}"
    )

    return 1


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    problems = check(root)
    # Listed, but they don't make the check fail.
    optional = [
        f"Optional: {problem}"
        for problem in check(root, optional=True)
        if problem not in problems
    ]
    print(
        "\n".join(problems + optional)
        or "Every piece of guarded code has a signed manual pass."
    )
    sys.exit(1 if problems else 0)
