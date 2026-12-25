# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
import platform
import sys
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from heretic.system import (
    HereticVersionInfo,
    get_cpu_info,
    get_cpu_info_dict,
    get_heretic_version_info,
    get_package_version,
    get_python_env_info_dict,
    get_requirements_dict,
    parse_heretic_version_info,
    vendor_backend,
)

COMMIT = "0112b4fc5a91f6cd7bdeba8d1960d5791cbbacff"
REPOSITORY = "https://github.com/Vinay-Umrethe/heretic.git"

# The direct_url.json files that pip 25.3 wrote when installing Heretic from Git with
# and without a revision, from a Git repository on disk, from a directory and from an
# archive URL, and the one that `uv sync` wrote for its editable install. Local paths
# are replaced with /home/user/heretic. A PyPI installation has no direct_url.json.
GIT_WITH_REVISION = (
    '{"url": "https://github.com/Vinay-Umrethe/heretic.git", "vcs_info": '
    '{"commit_id": "0112b4fc5a91f6cd7bdeba8d1960d5791cbbacff", '
    '"requested_revision": "master", "vcs": "git"}}'
)
GIT = (
    '{"url": "https://github.com/Vinay-Umrethe/heretic.git", "vcs_info": '
    '{"commit_id": "0112b4fc5a91f6cd7bdeba8d1960d5791cbbacff", "vcs": "git"}}'
)
GIT_ON_DISK = (
    '{"url": "file:///home/user/heretic", "vcs_info": '
    '{"commit_id": "0112b4fc5a91f6cd7bdeba8d1960d5791cbbacff", "vcs": "git"}}'
)
DIRECTORY = '{"dir_info": {}, "url": "file:///home/user/heretic"}'
EDITABLE = '{"url":"file:///home/user/heretic","dir_info":{"editable":true}}'
ARCHIVE_URL = (
    '{"archive_info": {"hash": "sha256=b19a413e01a0d6c77ea70f003aea2902bbd919eff2f2e0ffa645d90ac405a7ce", '
    '"hashes": {"sha256": "b19a413e01a0d6c77ea70f003aea2902bbd919eff2f2e0ffa645d90ac405a7ce"}}, '
    '"url": "https://github.com/Vinay-Umrethe/heretic/archive/refs/heads/master.zip"}'
)
# Not captured: the Git repository on disk as pip describes a Mercurial one.
MERCURIAL_ON_DISK = GIT_ON_DISK.replace('"vcs": "git"', '"vcs": "hg"')

LOCAL = HereticVersionInfo("2.2.0.dev0", "Local", False, {"type": "local"})


class VersionInfoTests(unittest.TestCase):
    def test_an_installation_without_direct_url_is_from_pypi(self) -> None:
        """An installation without a direct_url.json, or with an empty one, must be reported as a standard PyPI installation."""

        for direct_url in [None, ""]:
            self.assertEqual(
                parse_heretic_version_info("2.1.0", direct_url),
                HereticVersionInfo("2.1.0", "PyPI", True, {"type": "pypi"}),
                repr(direct_url),
            )

    def test_a_git_installation_names_the_revision_and_the_commit(self) -> None:
        """A Git installation must be reported with its URL, the requested revision if there is one, and the commit."""

        self.assertEqual(
            parse_heretic_version_info("2.2.0.dev0", GIT_WITH_REVISION),
            HereticVersionInfo(
                "2.2.0.dev0",
                f"Git ({REPOSITORY}@master - commit: {COMMIT})",
                False,
                {
                    "type": "git",
                    "url": REPOSITORY,
                    "commit_hash": COMMIT,
                    "requested_revision": "master",
                },
            ),
        )
        self.assertEqual(
            parse_heretic_version_info("2.2.0.dev0", GIT),
            HereticVersionInfo(
                "2.2.0.dev0",
                f"Git ({REPOSITORY} @ {COMMIT})",
                False,
                {
                    "type": "git",
                    "url": REPOSITORY,
                    "commit_hash": COMMIT,
                    "requested_revision": None,
                },
            ),
        )

    def test_a_git_repository_on_disk_is_git_not_local(self) -> None:
        """A Git installation from a repository on disk must be reported as Git, not as local code."""

        self.assertEqual(
            parse_heretic_version_info("2.2.0.dev0", GIT_ON_DISK).origin,
            f"Git (file:///home/user/heretic @ {COMMIT})",
        )

    def test_a_directory_is_local(self) -> None:
        """An installation from a directory, editable or not, or from another version control system on disk must be reported as local code."""

        for direct_url in [DIRECTORY, EDITABLE, MERCURIAL_ON_DISK]:
            self.assertEqual(
                parse_heretic_version_info("2.2.0.dev0", direct_url), LOCAL, direct_url
            )

    def test_an_archive_url_is_neither_pypi_nor_git_nor_local(self) -> None:
        """An installation from an archive URL must be reported without an origin and as non-standard."""

        self.assertEqual(
            parse_heretic_version_info("2.2.0.dev0", ARCHIVE_URL),
            HereticVersionInfo("2.2.0.dev0", None, False, {"type": "unknown"}),
        )

    def test_a_leading_v_is_removed_from_the_version(self) -> None:
        """A leading v must be removed from the version."""

        for direct_url in [None, GIT, DIRECTORY, ARCHIVE_URL]:
            self.assertEqual(
                parse_heretic_version_info("v2.1.0", direct_url).version,
                "2.1.0",
                direct_url,
            )


# A complete installation of fixture packages: version and requirements, as pip
# writes them into METADATA. heretic-fixture-missing is not installed, and
# heretic-fixture-extra-types has "extra" in its name but no extra marker.
PACKAGES = {
    "heretic-llm": (
        "2.1.0",
        [
            "Heretic_Fixture_Dep>=1.0",
            "heretic-fixture-missing~=1.0",
            'heretic-fixture-extra; extra == "hf"',
            'heretic-fixture-extra-types; python_version >= "3.11"',
            "torch",
        ],
    ),
    "torch": ("2.9.1+cpu", []),
    "torchaudio": ("2.9.1", ["torch"]),
    "torchvision": ("0.24.1+cpu", ["torch"]),
    "heretic-fixture-dep": ("1.0", ["heretic-fixture-dep2"]),
    "heretic-fixture-dep2": ("3.0", []),
    "heretic-fixture-extra": ("1.0", []),
    "heretic-fixture-extra-types": ("1.0", []),
}
# The same installation with a dependency cycle.
WITH_CYCLE = {**PACKAGES, "heretic-fixture-dep2": ("3.0", ["Heretic-Fixture-Dep"])}
# The same installation with a requirement that has no package name, as a broken
# METADATA file can have, before one that has. What follows its operator is the
# name of an installed package, which is needed only for an extra.
WITH_NAMELESS = {
    **PACKAGES,
    "heretic-fixture-dep": (
        "1.0",
        ["==heretic-fixture-extra", "heretic-fixture-dep2"],
    ),
}
REQUIREMENTS = [
    ("heretic-fixture-dep", "1.0"),
    ("heretic-fixture-dep2", "3.0"),
    ("heretic-fixture-extra-types", "1.0"),
    ("heretic-llm", "2.1.0"),
    ("torch", "2.9.1"),
    ("torchaudio", "2.9.1"),
    ("torchvision", "0.24.1"),
]


def install(
    directory: Path,
    packages: dict[str, tuple[str, list[str]]],
    direct_url: bytes | None,
) -> None:
    """
    Writes the .dist-info folders of the given packages into the given directory,
    with the given direct_url.json for heretic-llm.
    """

    for name, (version, requirements) in packages.items():
        folder = directory / f"{name.replace('-', '_')}-{version}.dist-info"
        folder.mkdir(parents=True)
        lines = [f"Name: {name}", f"Version: {version}"]
        lines += [f"Requires-Dist: {requirement}" for requirement in requirements]
        (folder / "METADATA").write_text("\n".join(lines) + "\n", encoding="utf-8")

        if name == "heretic-llm" and direct_url is not None:
            (folder / "direct_url.json").write_bytes(direct_url)


class InstalledPackagesTests(unittest.TestCase):
    from_pypi: Path
    from_source: Path
    unreadable: Path
    with_cycle: Path
    with_nameless: Path

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.from_pypi = root / "pypi"
        cls.from_source = root / "source"
        cls.unreadable = root / "unreadable"
        cls.with_cycle = root / "cycle"
        cls.with_nameless = root / "nameless"
        install(cls.from_pypi, PACKAGES, None)
        install(cls.from_source, PACKAGES, EDITABLE.encode())
        install(cls.unreadable, PACKAGES, b"\xff\xfe not UTF-8")
        install(cls.with_cycle, WITH_CYCLE, None)
        install(cls.with_nameless, WITH_NAMELESS, None)

    def use(self, installation: Path) -> None:
        """Puts the installation first on the search path for installed packages, until the test ends."""

        sys.path.insert(0, str(installation))
        self.addCleanup(sys.path.remove, str(installation))

    def test_the_version_info_of_a_pypi_installation_is_read(self) -> None:
        """The version info must come from the installed package's version, without a direct_url.json."""

        self.use(self.from_pypi)
        self.assertEqual(
            get_heretic_version_info(),
            HereticVersionInfo("2.1.0", "PyPI", True, {"type": "pypi"}),
        )

    def test_the_version_info_of_a_source_installation_is_read(self) -> None:
        """The version info must come from the installed package's version and its direct_url.json."""

        self.use(self.from_source)
        self.assertEqual(
            get_heretic_version_info(),
            HereticVersionInfo("2.1.0", "Local", False, {"type": "local"}),
        )

    def test_an_unreadable_direct_url_is_treated_as_missing(self) -> None:
        """A direct_url.json that is not UTF-8 must be treated as missing, without an error."""

        self.use(self.unreadable)
        self.assertEqual(
            get_heretic_version_info(),
            HereticVersionInfo("2.1.0", "PyPI", True, {"type": "pypi"}),
        )

    def test_the_requirements_are_every_installed_dependency_sorted(self) -> None:
        """The requirements must be every installed package that heretic-llm and torch depend on, sorted, with versions."""

        self.use(self.from_pypi)
        self.assertEqual(list(get_requirements_dict().items()), REQUIREMENTS)

    def test_heretic_installed_from_source_is_left_out(self) -> None:
        """heretic-llm itself must be left out when it was installed from source."""

        self.use(self.from_source)
        self.assertEqual(
            list(get_requirements_dict().items()),
            [item for item in REQUIREMENTS if item[0] != "heretic-llm"],
        )

    def test_a_dependency_cycle_ends_the_walk(self) -> None:
        """A dependency cycle must not make the walk endless."""

        self.use(self.with_cycle)
        # In a thread of its own, so that an endless walk fails this test instead of
        # hanging the suite. The walk takes milliseconds.
        result: list[dict[str, str]] = []
        walk = threading.Thread(
            target=lambda: result.append(get_requirements_dict()), daemon=True
        )
        walk.start()
        walk.join(timeout=10)

        self.assertFalse(walk.is_alive(), "the walk did not end within 10 s")
        self.assertEqual(list(result[0].items()), REQUIREMENTS)

    def test_a_requirement_without_a_name_is_skipped(self) -> None:
        """A requirement without a package name must be skipped, not looked up by a later part of it, and the walk must go on."""

        self.use(self.with_nameless)

        try:
            requirements = get_requirements_dict()
        except Exception as error:
            self.fail(f"A requirement without a name made the walk fail: {error!r}")

        self.assertEqual(list(requirements.items()), REQUIREMENTS)

    def test_a_dependency_needed_only_for_an_extra_is_left_out(self) -> None:
        """A dependency that is needed only for an extra must be left out, even if it is installed."""

        self.use(self.from_pypi)
        self.assertNotIn("heretic-fixture-extra", get_requirements_dict())

    def test_a_dependency_that_is_not_installed_is_left_out(self) -> None:
        """A dependency that is not installed must be left out, without an error."""

        self.use(self.from_pypi)
        self.assertNotIn("heretic-fixture-missing", get_requirements_dict())

    def test_a_local_version_suffix_is_removed(self) -> None:
        """A local version suffix like +cpu must be removed, and other versions kept as they are."""

        self.use(self.from_pypi)
        self.assertEqual(get_package_version("torch"), "2.9.1")
        self.assertEqual(get_package_version("torchaudio"), "2.9.1")
        self.assertEqual(get_package_version("Heretic_Fixture_Dep"), "1.0")


class PythonEnvironmentTests(unittest.TestCase):
    def test_conda_is_recognized_also_with_a_venv_on_top(self) -> None:
        """A Python with CONDA_PREFIX set must be reported as Conda, also in a virtual environment."""

        conda = {"CONDA_PREFIX": "/fixture/conda"}
        for prefix in ["/fixture/conda", "/fixture/venv"]:
            self.assertEqual(
                get_python_env_info_dict(conda, prefix, "/fixture/conda")[
                    "environment"
                ],
                "Conda",
                prefix,
            )

    def test_a_venv_is_recognized_by_its_prefix(self) -> None:
        """A Python whose prefix differs from its base prefix must be reported as a virtual environment."""

        self.assertEqual(
            get_python_env_info_dict({}, "/fixture/venv", "/fixture/base")[
                "environment"
            ],
            "Virtualenv/Venv",
        )

    def test_otherwise_the_system_python_is_used(self) -> None:
        """A Python without CONDA_PREFIX whose prefix is its base prefix must be reported as the system's."""

        self.assertEqual(
            get_python_env_info_dict({}, "/fixture/base", "/fixture/base"),
            {
                "version": platform.python_version(),
                "implementation": platform.python_implementation(),
                "compiler": platform.python_compiler(),
                "environment": "System",
            },
        )

    def test_the_running_python_is_described_by_default(self) -> None:
        """Without arguments, the running Python's environment variables and prefixes must be used."""

        # The default prefixes are told apart only in a virtual environment (uv run),
        # where sys.prefix and sys.base_prefix differ.
        conda_prefix = os.environ.pop("CONDA_PREFIX", None)

        try:
            self.assertEqual(
                get_python_env_info_dict(),
                get_python_env_info_dict({}, sys.prefix, sys.base_prefix),
            )
            os.environ["CONDA_PREFIX"] = sys.prefix
            self.assertEqual(get_python_env_info_dict()["environment"], "Conda")
        finally:
            if conda_prefix is None:
                os.environ.pop("CONDA_PREFIX", None)
            else:
                os.environ["CONDA_PREFIX"] = conda_prefix


class CpuInfoTests(unittest.TestCase):
    def test_the_cpu_is_described_by_its_brand_and_identifiers(self) -> None:
        """The CPU must be described by its brand, then its family, model and stepping."""

        # Each call runs py-cpuinfo in a process of its own that takes about a second.
        with ThreadPoolExecutor() as pool:
            description = pool.submit(get_cpu_info)
            info = get_cpu_info_dict()

        self.assertEqual(
            description.result(),
            f"{info['brand'] or 'Unknown CPU'} (Family {info['family']}, "
            f"Model {info['model']}, Stepping {info['stepping']})",
        )


class VendorBackendTests(unittest.TestCase):
    def test_the_module_of_torch_by_that_name_is_returned(self) -> None:
        # Every build of PyTorch has torch.xpu, also the one for CPUs.
        self.assertIs(
            vendor_backend("xpu"),
            torch.xpu,
            "vendor_backend(name) must return torch.<name>",
        )

    def test_a_backend_that_is_not_installed_raises_attribute_error(self) -> None:
        # No extension adds torch.mlu here.
        with self.assertRaisesRegex(
            AttributeError,
            "has no attribute 'mlu'",
            msg="vendor_backend must raise AttributeError for a backend that no "
            "extension has added to torch, as torch.<name> does",
        ):
            vendor_backend("mlu")


if __name__ == "__main__":
    unittest.main()
