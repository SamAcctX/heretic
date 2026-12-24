# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
import unittest
from collections.abc import Mapping

from heretic_cli import isolated_settings_sources
from pydantic import ValidationError

from heretic.config import ScorerConfig, Settings
from heretic.errors import ConfigurationError


class ScorerConfigTests(unittest.TestCase):
    def test_accepts_slug_like_instance_name(self) -> None:
        config = ScorerConfig(
            plugin="heretic.scorers.keyword_rate.KeywordRate",
            optimization="minimize",
            instance_name="small-1",
        )

        self.assertEqual(config.instance_name, "small-1")

    def test_rejects_empty_instance_name(self) -> None:
        with self.assertRaises(ValidationError):
            ScorerConfig(
                plugin="heretic.scorers.keyword_rate.KeywordRate",
                optimization="minimize",
                instance_name=" \t",
            )

    def test_rejects_whitespace_in_instance_name(self) -> None:
        for instance_name in ["small name", "small\tname", "small\nname"]:
            with self.subTest(instance_name=instance_name):
                with self.assertRaisesRegex(
                    ValidationError, "whitespace is not allowed"
                ):
                    ScorerConfig(
                        plugin="heretic.scorers.keyword_rate.KeywordRate",
                        optimization="minimize",
                        instance_name=instance_name,
                    )

    def test_rejects_dot_in_instance_name(self) -> None:
        with self.assertRaisesRegex(ValidationError, "'\\.' is not allowed"):
            ScorerConfig(
                plugin="heretic.scorers.keyword_rate.KeywordRate",
                optimization="minimize",
                instance_name="small.name",
            )


class ModelValidateInitOnlyTests(unittest.TestCase):
    def validate(
        self,
        values: dict,
        config_toml: str,
        argv: tuple[str, ...] = ("heretic",),
        environment: Mapping[str, str] = {},
    ) -> Settings:
        with isolated_settings_sources({"config.toml": config_toml}, argv, environment):
            return Settings.model_validate_init_only(values, Settings(model="current"))

    def test_keeps_plugin_tables_from_values(self) -> None:
        settings = self.validate(
            {
                "model": "model",
                "modifier": {"Abliteration": {"row_normalization": "pre"}},
            },
            'save_directory = "toml"\n'
            "[modifier.Abliteration]\nwinsorization_quantile = 0.5\n",
            ("heretic", "--save-directory", "current"),
        )

        self.assertEqual(
            settings.model_extra,
            {"modifier": {"Abliteration": {"row_normalization": "pre"}}},
        )
        # Settings with exclude=True come from the current settings.
        self.assertEqual(settings.save_directory, "current")

    def test_drops_plugin_tables_missing_from_values(self) -> None:
        settings = self.validate(
            {"model": "model"},
            "[modifier.Abliteration]\nwinsorization_quantile = 0.5\n",
        )

        self.assertEqual(settings.model_extra, {})

    def test_other_sources_do_not_override_values(self) -> None:
        values = {
            "model": "model",
            "n_trials": 50,
            "max_response_length": 60,
            "n_startup_trials": 20,
        }

        settings = self.validate(
            values,
            "n_trials = 7\n",
            ("heretic", "--n-startup-trials", "3"),
            {"HERETIC_MAX_RESPONSE_LENGTH": "9"},
        )

        for name, value in values.items():
            self.assertEqual(getattr(settings, name), value)

    def test_settings_missing_from_values_get_defaults(self) -> None:
        settings = self.validate(
            {"model": "model"},
            "n_trials = 7\n",
            ("heretic", "--n-startup-trials", "3"),
            {"HERETIC_MAX_RESPONSE_LENGTH": "9"},
        )

        for name in ["n_trials", "max_response_length", "n_startup_trials"]:
            self.assertEqual(
                getattr(settings, name), Settings.model_fields[name].default
            )

    def test_stored_unknown_keys_load(self) -> None:
        values = {
            "model": "model",
            "n_trails": 2,
            "scorer": {"KeywordRate": {"keyword_marker": ["sorry"]}},
        }

        try:
            settings = self.validate(values, "")
        except Exception as error:
            self.fail(
                "settings stored by heretic must load also when they hold a key that "
                f"names no setting, such as one of another version: {error!r}"
            )

        self.assertEqual(
            settings.model_extra,
            {
                "n_trails": 2,
                "scorer": {"KeywordRate": {"keyword_marker": ["sorry"]}},
            },
            "stored settings must keep the keys that name no setting as they are",
        )

    def test_keeps_top_level_tables_from_values(self) -> None:
        settings = self.validate(
            {"model": "model", "max_memory": {"0": "20GiB"}},
            'max_memory = { "1" = "8GiB" }\n',
        )

        self.assertEqual(settings.max_memory, {"0": "20GiB"})


class ConfigFileSelectionTests(unittest.TestCase):
    def settings(
        self, config_files: dict[str, str], heretic_config: str | None = None
    ) -> Settings:
        environment = {"HERETIC_CONFIG_FILE": heretic_config} if heretic_config else {}

        with isolated_settings_sources(config_files, environment=environment):
            return Settings(model="dummy")

    def test_environment_variable_selects_file(self) -> None:
        settings = self.settings({"custom.toml": "n_trials = 42\n"}, "custom.toml")

        self.assertEqual(settings.n_trials, 42)

    def test_default_config_toml_still_loaded(self) -> None:
        settings = self.settings({"config.toml": "n_trials = 42\n"})

        self.assertEqual(settings.n_trials, 42)

    def test_missing_default_config_file_is_silent(self) -> None:
        settings = self.settings({})

        self.assertEqual(settings.n_trials, Settings.model_fields["n_trials"].default)

    def test_missing_configured_file_aborts(self) -> None:
        with self.assertRaisesRegex(
            ConfigurationError,
            "^Configuration file 'missing.toml' does not exist$",
            msg="a file named by HERETIC_CONFIG_FILE that does not exist must be a "
            "configuration error that names it",
        ):
            self.settings({}, "missing.toml")

    def test_configured_default_file_missing_aborts(self) -> None:
        # Unlike a missing implicit default, this counts as a configuration error.
        with self.assertRaisesRegex(
            ConfigurationError,
            "^Configuration file 'config.toml' does not exist$",
            msg="a file named by HERETIC_CONFIG_FILE that does not exist must be a "
            "configuration error that names it, also when it is config.toml",
        ):
            self.settings({}, "config.toml")

    def test_config_toml_linking_to_nothing_aborts(self) -> None:
        with (
            isolated_settings_sources(),
            self.assertRaisesRegex(
                ConfigurationError,
                "^Configuration file 'config.toml' is not a file$",
                msg="a config.toml that is a link to nothing must be a configuration "
                "error that says that it is not a file, not skipped",
            ),
        ):
            os.symlink("nowhere.toml", "config.toml")
            Settings(model="dummy")

    def test_plugin_tables_are_kept(self) -> None:
        settings = self.settings(
            {
                "config.toml": "[scorer.KeywordRate]\nkeyword_markers = ['sorry']\n"
                "[modifier.Abliteration]\nwinsorization_quantile = 0.5\n"
            }
        )

        self.assertEqual(
            settings.model_extra,
            {
                "scorer": {"KeywordRate": {"keyword_markers": ["sorry"]}},
                "modifier": {"Abliteration": {"winsorization_quantile": 0.5}},
            },
            "the plugin tables [scorer.*] and [modifier.*] are the keys of "
            "config.toml that name no setting and must be kept",
        )


class SettingsUploadTagsTests(unittest.TestCase):
    def test_default_upload_tags(self) -> None:
        with isolated_settings_sources():
            settings = Settings(model="dummy")
            self.assertEqual(
                settings.upload_tags,
                ["uncensored", "decensored", "abliterated"],
            )

    def test_custom_upload_tags_override(self) -> None:
        with isolated_settings_sources():
            settings = Settings(model="dummy", upload_tags=["custom-tag", "experiment"])
            self.assertEqual(settings.upload_tags, ["custom-tag", "experiment"])

    def test_empty_upload_tags(self) -> None:
        with isolated_settings_sources():
            settings = Settings(model="dummy", upload_tags=[])
            self.assertEqual(settings.upload_tags, [])

    def test_upload_tags_from_cli(self) -> None:
        with isolated_settings_sources(
            argv=("heretic", "--upload-tags", '["cli-tag", "test"]')
        ):
            settings = Settings(model="dummy")
            self.assertEqual(settings.upload_tags, ["cli-tag", "test"])


if __name__ == "__main__":
    unittest.main()
