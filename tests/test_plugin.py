# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import json
import operator
import os
import sys
import tempfile
import tomllib
import unittest
from collections.abc import Callable
from typing import Annotated, Any, Union
from unittest.mock import patch

from heretic_cli import isolated_settings_sources
from pydantic import BaseModel, ValidationError, model_validator

from heretic.config import DatasetSpecification, Settings
from heretic.errors import ConfigurationError
from heretic.plugin import Plugin, get_plugin_namespace
from heretic.utils import generate_config_toml


class DummyNestedSettings(BaseModel):
    commit: str | None = None
    name: str = "default"


class DummySettings(BaseModel):
    value: int = 0
    optional: str | None = None
    nested: DummyNestedSettings = DummyNestedSettings()


FULL_SETTINGS = {
    "value": 42,
    "optional": None,
    "nested": {"commit": None, "name": "default"},
}


class DummyPlugin(Plugin):
    settings: DummySettings


class WriteSettingsToConfigTests(unittest.TestCase):
    def make_settings(self) -> Settings:
        # Ensure no config.toml or HERETIC_* environment variables
        # from the surrounding environment leak into the test.
        with tempfile.TemporaryDirectory() as directory:
            environment = {
                key: value
                for key, value in os.environ.items()
                if not key.startswith("HERETIC_")
            }
            previous_directory = os.getcwd()
            os.chdir(directory)
            try:
                with (
                    patch.dict(os.environ, environment, clear=True),
                    patch.object(sys, "argv", ["heretic"]),
                ):
                    return Settings(model="dummy")
            finally:
                os.chdir(previous_directory)

    def make_plugin(self, heretic_settings: Settings) -> DummyPlugin:
        return DummyPlugin(
            heretic_settings=heretic_settings,
            settings=DummySettings(value=42),
        )

    def test_records_effective_settings_without_config_file(self) -> None:
        # Without a configuration file, model_extra starts out empty,
        # and the plugin's settings must still be recorded.
        heretic_settings = self.make_settings()
        self.assertEqual(heretic_settings.model_extra, {})

        self.make_plugin(heretic_settings).write_settings_to_config("scorer", None)

        self.assertEqual(
            heretic_settings.model_extra,
            {"scorer": {"DummyPlugin": FULL_SETTINGS}},
        )

    def test_records_instance_settings_under_instance_key(self) -> None:
        heretic_settings = self.make_settings()

        self.make_plugin(heretic_settings).write_settings_to_config("scorer", "small")

        self.assertEqual(
            heretic_settings.model_extra,
            {"scorer": {"DummyPlugin_small": FULL_SETTINGS}},
        )

    def test_captures_runtime_mutations(self) -> None:
        # Plugins resolve settings values at runtime (e.g. pinned dataset
        # commits); the recorded settings must reflect those mutations.
        heretic_settings = self.make_settings()
        plugin = self.make_plugin(heretic_settings)

        plugin.settings.value = 7
        plugin.settings.optional = "resolved"
        plugin.settings.nested.commit = "abc"

        plugin.write_settings_to_config("modifier", None)

        self.assertEqual(
            heretic_settings.model_extra,
            {
                "modifier": {
                    "DummyPlugin": {
                        "value": 7,
                        "optional": "resolved",
                        "nested": {"commit": "abc", "name": "default"},
                    }
                }
            },
        )

    def test_recorded_settings_survive_serialization_roundtrip(self) -> None:
        heretic_settings = self.make_settings()
        self.make_plugin(heretic_settings).write_settings_to_config("scorer", None)

        # This is how settings are stored in study journal files and
        # reproduce.json, and how they are restored when resuming
        # a study or reproducing a model.
        restored = Settings.model_validate_init_only(
            json.loads(heretic_settings.model_dump_json()), heretic_settings
        )

        self.assertEqual(
            restored.model_extra,
            {"scorer": {"DummyPlugin": FULL_SETTINGS}},
        )

    def exported_scorer_tables(self, rule: str, heretic_settings: Settings) -> Any:
        """
        Returns the scorer tables of the settings exported to TOML and read back,
        or fails with the rule.
        """

        try:
            return tomllib.loads(generate_config_toml(heretic_settings))["scorer"]
        except Exception as error:
            self.fail(f"{rule}: {error!r}")

    def test_recorded_settings_appear_in_generated_config_toml(self) -> None:
        heretic_settings = self.make_settings()
        self.make_plugin(heretic_settings).write_settings_to_config("scorer", None)

        # None values are omitted (TOML has no null value); they fall back
        # to their defaults when the settings are validated.
        rule = "recorded settings must be exported to TOML without their None values"
        self.assertEqual(
            self.exported_scorer_tables(rule, heretic_settings),
            {"DummyPlugin": {"value": 42, "nested": {"name": "default"}}},
            rule,
        )

    def test_none_values_are_omitted_from_config_toml(self) -> None:
        heretic_settings = self.make_settings()
        plugin = self.make_plugin(heretic_settings)
        plugin.settings.value = 0
        plugin.settings.nested.commit = "abc"
        plugin.write_settings_to_config("scorer", None)

        rule = (
            "only None values must be left out of the TOML export: a value that is "
            "false as a condition and a nested value set at run time must be kept"
        )
        self.assertEqual(
            self.exported_scorer_tables(rule, heretic_settings),
            {
                "DummyPlugin": {
                    "value": 0,
                    "nested": {"commit": "abc", "name": "default"},
                }
            },
            rule,
        )

    def test_recorded_settings_feed_back_into_plugin_validation(self) -> None:
        # The recorded settings must be readable by the same mechanism
        # that reads raw settings from the configuration file, so that
        # resuming a study or reproducing a model restores them exactly.
        heretic_settings = self.make_settings()
        self.make_plugin(heretic_settings).write_settings_to_config("scorer", None)

        validated = DummyPlugin.validate_settings(
            heretic_settings.model_extra, "scorer", None
        )

        self.assertEqual(
            validated,
            DummySettings(value=42),
            "recorded settings must validate back to the plugin's settings",
        )

    def test_records_multiple_instances_independently(self) -> None:
        heretic_settings = self.make_settings()
        extra = heretic_settings.model_extra
        assert extra is not None

        first = self.make_plugin(heretic_settings)
        second = self.make_plugin(heretic_settings)

        # Different values ensure that neither instance overwrites the other.
        first.settings.value = 10
        second.settings.value = 20

        first.write_settings_to_config("scorer", "small")
        second.write_settings_to_config("scorer", "large")

        self.assertEqual(
            extra["scorer"],
            {
                "DummyPlugin_small": {**FULL_SETTINGS, "value": 10},
                "DummyPlugin_large": {**FULL_SETTINGS, "value": 20},
            },
        )

    def test_repeated_writes_update_recorded_settings(self) -> None:
        heretic_settings = self.make_settings()
        extra = heretic_settings.model_extra
        assert extra is not None

        plugin = self.make_plugin(heretic_settings)

        plugin.write_settings_to_config("scorer", None)

        # Subsequent writes must capture settings mutations made at runtime.
        plugin.settings.value = 123
        plugin.write_settings_to_config("scorer", None)

        self.assertEqual(
            extra["scorer"]["DummyPlugin"]["value"],
            123,
        )

    def test_nested_none_values_fail_toml_serialization(self) -> None:
        heretic_settings = self.make_settings()
        extra = heretic_settings.model_extra
        assert extra is not None

        # None values inside lists cannot be represented in TOML and must
        # cause serialization to fail rather than be silently removed.
        extra["scorer"] = {
            "DummyPlugin": {
                "values": [1, None, 3],
            }
        }

        with self.assertRaises(
            TypeError, msg="a None value inside a list must fail TOML serialization"
        ):
            generate_config_toml(heretic_settings)

    def test_plugins_without_settings_do_not_create_config_entries(self) -> None:
        heretic_settings = self.make_settings()

        plugin = DummyPluginWithoutSettings(
            heretic_settings=heretic_settings,
        )
        plugin.write_settings_to_config("scorer", None)

        self.assertEqual(heretic_settings.model_extra, {})


class DummyPluginWithoutSettings(Plugin):
    pass


class OptionalSettingsPlugin(Plugin):
    settings: DummySettings | None


# A plugin written with typing.Optional, which is a typing.Union before Python 3.14,
# unlike `X | None`. Built at run time, because ruff rewrites that annotation.
TypingOptionalSettingsPlugin: type[Plugin] = type(
    "TypingOptionalSettingsPlugin",
    (Plugin,),
    {"__annotations__": {"settings": operator.getitem(Union, (DummySettings, None))}},
)


class AnnotatedOptionalSettingsPlugin(Plugin):
    settings: Annotated[DummySettings | None, "metadata"]


class UnionSettingsPlugin(Plugin):
    settings: DummySettings | DummyNestedSettings


class IntSettingsPlugin(Plugin):
    settings: int


class ListSettingsPlugin(Plugin):
    settings: list[DummySettings]


class AnnotatedSettingsPlugin(Plugin):
    settings: Annotated[DummySettings, "metadata"]


class ConstructorPlugin(Plugin):
    def __init__(self) -> None:
        pass


class ListSettings(BaseModel):
    markers: list[str] = []


class ListPlugin(Plugin):
    settings: ListSettings


class RangeSettings(BaseModel):
    low: int = 0
    high: int = 1

    @model_validator(mode="after")
    def check_order(self) -> "RangeSettings":
        if self.low > self.high:
            raise ValueError("low must not be above high")
        return self


class RangePlugin(Plugin):
    settings: RangeSettings


class PromptsSettings(BaseModel):
    prompts: DatasetSpecification = []


class PromptsPlugin(Plugin):
    settings: PromptsSettings


def heretic_settings() -> Settings:
    """
    Returns heretic's settings, built without reading the surroundings.
    """

    with isolated_settings_sources():
        return Settings(model="dummy")


UNKNOWN = "Extra inputs are not permitted"

# A base table and an instance table, each with a key that names no setting.
TABLES_WITH_UNKNOWN_KEYS = {
    "scorer": {
        "DummyPlugin": {"value": 1, "valeu": 2},
        "DummyPlugin_small": {"nested": {"name": "small"}, "optinal": "x", "nmae": "y"},
    }
}


class SettingsContractTests(unittest.TestCase):
    def call(self, rule: str, call: Callable[[], object]) -> object:
        """
        Returns what the call returns, or fails with the rule.
        """

        try:
            return call()
        except Exception as error:
            self.fail(f"{rule}: {error!r}")

    def raised(self, rule: str, call: Callable[[], object]) -> Exception:
        """
        Returns the error that the call raises, or fails with the rule.
        """

        try:
            call()
        except Exception as error:
            return error
        self.fail(f"{rule}, but nothing was raised")

    def check_error(
        self,
        rule: str,
        call: Callable[[], object],
        error_type: type[Exception],
        message: str,
    ) -> None:
        """
        Checks that the call raises exactly the given type of error with exactly
        the given message.
        """

        error = self.raised(rule, call)
        self.assertEqual((type(error), str(error)), (error_type, message), rule)

    def test_optional_settings_annotation_is_rejected(self) -> None:
        for plugin in [
            OptionalSettingsPlugin,
            TypingOptionalSettingsPlugin,
            AnnotatedOptionalSettingsPlugin,
        ]:
            with self.subTest(plugin=plugin.__name__):
                self.check_error(
                    f"a settings annotation {plugin.__annotations__['settings']} "
                    "must be rejected as Optional",
                    plugin.get_settings_model,
                    TypeError,
                    f"{plugin.__name__}.settings must not be Optional; use a "
                    "non-optional pydantic.BaseModel subclass "
                    "(e.g. `settings: Settings`).",
                )

    def test_settings_annotation_that_is_not_a_model_is_rejected(self) -> None:
        for plugin in [UnionSettingsPlugin, IntSettingsPlugin, ListSettingsPlugin]:
            with self.subTest(plugin=plugin.__name__):
                self.check_error(
                    f"a settings annotation {plugin.__annotations__['settings']} "
                    "must be rejected as not a pydantic model",
                    plugin.get_settings_model,
                    TypeError,
                    f"{plugin.__name__}.settings must be annotated with a "
                    "pydantic.BaseModel subclass",
                )

    def test_settings_model_is_read_from_the_annotation(self) -> None:
        for plugin, model, rule in [
            (
                DummyPlugin,
                DummySettings,
                "the settings model must be the annotated pydantic model",
            ),
            (
                AnnotatedSettingsPlugin,
                DummySettings,
                "an Annotated settings annotation must give the model inside it",
            ),
            (
                DummyPluginWithoutSettings,
                None,
                "a plugin without a settings annotation must have no settings model",
            ),
        ]:
            self.assertIs(self.call(rule, plugin.get_settings_model), model, rule)

    def test_plugin_defining_a_constructor_is_rejected(self) -> None:
        self.check_error(
            "a plugin that defines __init__ must be rejected",
            ConstructorPlugin.validate_contract,
            TypeError,
            "ConstructorPlugin must not define __init__(). Use an optional "
            "init(ctx) method for plugin-specific initialization.",
        )

        self.call(
            "a plugin that inherits Plugin.__init__ must be accepted",
            DummyPlugin.validate_contract,
        )

    def test_plugin_with_a_settings_model_needs_its_settings(self) -> None:
        settings = heretic_settings()

        self.check_error(
            "a plugin with a settings model must not be created without settings",
            lambda: DummyPlugin(heretic_settings=settings),
            ValueError,
            "DummyPlugin requires settings to be validated",
        )

        self.check_error(
            "a plugin's settings must be an instance of its settings model",
            lambda: DummyPlugin(
                heretic_settings=settings, settings=DummyNestedSettings()
            ),
            TypeError,
            "DummyPlugin.settings must be an instance of DummySettings",
        )

    def test_plugin_namespace_is_read_from_its_table(self) -> None:
        for tables, table, rule in [
            (None, {}, "a plugin table that is not configured must read as empty"),
            (
                {"scorer": {}},
                {},
                "a plugin table that is not configured must read as empty",
            ),
            (
                {"scorer": {"DummyPlugin": {"value": 1}, "Other": {"value": 2}}},
                {"value": 1},
                "a plugin table must be read from the path that its name gives",
            ),
        ]:
            self.assertEqual(
                self.call(
                    rule, lambda: get_plugin_namespace(tables, "scorer.DummyPlugin")
                ),
                table,
                rule,
            )

    def test_plugin_namespace_that_is_not_a_table_is_rejected(self) -> None:
        self.check_error(
            "a plugin table that is not a table must be rejected",
            lambda: get_plugin_namespace(
                {"scorer": {"DummyPlugin": 5}}, "scorer.DummyPlugin"
            ),
            ConfigurationError,
            "Plugin namespace [scorer.DummyPlugin] must be a table/object, got int",
        )

    def test_instance_table_is_merged_over_the_base_table(self) -> None:
        tables = {
            "scorer": {
                "DummyPlugin": {
                    "value": 1,
                    "optional": "base",
                    "nested": {"commit": "abc", "name": "base"},
                },
                "DummyPlugin_small": {"value": 2, "nested": {"name": "small"}},
            }
        }

        for plugin, raw, instance_name, settings, rule in [
            (
                DummyPlugin,
                tables,
                "small",
                {
                    "value": 2,
                    "optional": "base",
                    "nested": {"commit": "abc", "name": "small"},
                },
                (
                    "an instance's settings must be its table merged over the base "
                    "table, nested tables included"
                ),
            ),
            (
                DummyPlugin,
                tables,
                None,
                tables["scorer"]["DummyPlugin"],
                "settings without an instance must be the base table alone",
            ),
            (
                DummyPlugin,
                {"scorer": {"DummyPlugin_small": {"value": 2}}},
                "small",
                {"value": 2},
                "an instance's table must be read without a base table too",
            ),
            (
                DummyPluginWithoutSettings,
                {"scorer": {"DummyPluginWithoutSettings": {"value": 1}}},
                None,
                {},
                "a plugin without a settings model must read no settings",
            ),
        ]:
            self.assertEqual(
                self.call(
                    rule, lambda: plugin.get_settings_raw(raw, "scorer", instance_name)
                ),
                settings,
                rule,
            )

    def check_unknown_keys(
        self, rule: str, tables: dict[str, Any], instance_name: str | None, keys: str
    ) -> None:
        """
        Checks that reading and validating the plugin's settings from the given
        tables are configuration errors that name the given keys.
        """

        message = f"Invalid plugin settings: {keys}"

        for read in (DummyPlugin.get_settings_raw, DummyPlugin.validate_settings):
            with self.subTest(read=read.__name__):
                self.check_error(
                    rule,
                    lambda: read(tables, "scorer", instance_name),
                    ConfigurationError,
                    message,
                )

    def test_unknown_key_in_base_table(self) -> None:
        self.check_unknown_keys(
            "a key in a plugin table that names no setting of the plugin must be "
            "a configuration error that names the table and the key",
            {
                "scorer": {
                    "DummyPlugin": TABLES_WITH_UNKNOWN_KEYS["scorer"]["DummyPlugin"]
                }
            },
            None,
            f"scorer.DummyPlugin.valeu: {UNKNOWN}",
        )

    def test_unknown_key_in_instance_table(self) -> None:
        self.check_unknown_keys(
            "a key in a plugin instance's table that names no setting of the plugin "
            "must be a configuration error that names the instance table and the key",
            {
                "scorer": {
                    "DummyPlugin_small": TABLES_WITH_UNKNOWN_KEYS["scorer"][
                        "DummyPlugin_small"
                    ]
                }
            },
            "small",
            f"scorer.DummyPlugin_small.optinal: {UNKNOWN}; "
            f"scorer.DummyPlugin_small.nmae: {UNKNOWN}",
        )

    def test_unknown_keys_in_both_tables(self) -> None:
        self.check_unknown_keys(
            "the keys that name no setting in the base table and in the instance "
            "table must all be named, each by its table",
            TABLES_WITH_UNKNOWN_KEYS,
            "small",
            f"scorer.DummyPlugin.valeu: {UNKNOWN}; "
            f"scorer.DummyPlugin_small.optinal: {UNKNOWN}; "
            f"scorer.DummyPlugin_small.nmae: {UNKNOWN}",
        )

    def test_stored_settings_tolerate_unknown_keys(self) -> None:
        rule = (
            "settings stored by heretic must be read also when their plugin tables "
            "hold keys that name no setting, such as those of another version, "
            "leaving those keys out"
        )
        self.assertEqual(
            self.call(
                rule,
                lambda: DummyPlugin.get_settings_raw(
                    TABLES_WITH_UNKNOWN_KEYS, "scorer", "small", allow_unknown_keys=True
                ),
            ),
            {"value": 1, "nested": {"name": "small"}},
            rule,
        )
        self.assertEqual(
            self.call(
                rule,
                lambda: DummyPlugin.validate_settings(
                    TABLES_WITH_UNKNOWN_KEYS, "scorer", "small", allow_unknown_keys=True
                ),
            ),
            DummySettings(value=1, nested=DummyNestedSettings(name="small")),
            rule,
        )


NOT_AN_INTEGER = "Input should be a valid integer, unable to parse string as an integer"
NOT_A_STRING = "Input should be a valid string"
MISSING = "Field required"


class SettingsValidationTests(unittest.TestCase):
    def validate(
        self,
        rule: str,
        plugin: type[Plugin],
        tables: dict[str, Any],
        instance_name: str | None,
    ) -> BaseModel | None:
        """
        Returns the plugin's settings validated from the given tables,
        or fails with the rule.
        """

        try:
            return plugin.validate_settings(tables, "scorer", instance_name)
        except Exception as error:
            self.fail(f"{rule}: {error!r}")

    def check_invalid(
        self,
        rule: str,
        plugin: type[Plugin],
        tables: dict[str, Any],
        instance_name: str | None,
        problems: list[str],
    ) -> None:
        """
        Checks that validating the plugin's settings from the given tables is
        a configuration error with the given problems, caused by pydantic's error.
        """

        try:
            plugin.validate_settings(tables, "scorer", instance_name)
        except Exception as error:
            self.assertEqual(
                (type(error), str(error)),
                (ConfigurationError, f"Invalid plugin settings: {'; '.join(problems)}"),
                rule,
            )
            self.assertIsInstance(
                error.__cause__, ValidationError, f"{rule}, caused by pydantic's error"
            )
        else:
            self.fail(f"{rule}, but nothing was raised")

    def test_valid_settings_are_validated(self) -> None:
        tables = {
            "scorer": {
                "DummyPlugin": {"value": 1, "nested": {"name": "base"}},
                "DummyPlugin_small": {"value": 2},
            }
        }

        rule = "an instance's settings must be validated from its merged tables"
        self.assertEqual(
            self.validate(rule, DummyPlugin, tables, "small"),
            DummySettings(value=2, nested=DummyNestedSettings(name="base")),
            rule,
        )

        rule = "a plugin without a settings model must have no settings"
        self.assertIsNone(
            self.validate(rule, DummyPluginWithoutSettings, tables, None), rule
        )

    def test_invalid_value_is_named_by_its_table_and_key(self) -> None:
        self.check_invalid(
            "an invalid value must be named by its table and key",
            DummyPlugin,
            {"scorer": {"DummyPlugin": {"value": "many"}}},
            None,
            [f"scorer.DummyPlugin.value: {NOT_AN_INTEGER}"],
        )

    def test_invalid_value_is_named_in_the_table_that_sets_it(self) -> None:
        self.check_invalid(
            "an invalid value that the instance table sets must be named in that table",
            DummyPlugin,
            {
                "scorer": {
                    "DummyPlugin": {"value": 1},
                    "DummyPlugin_small": {"value": "many"},
                }
            },
            "small",
            [f"scorer.DummyPlugin_small.value: {NOT_AN_INTEGER}"],
        )

        self.check_invalid(
            "an invalid value that only the base table sets must be named in "
            "the base table, also for an instance",
            DummyPlugin,
            {
                "scorer": {
                    "DummyPlugin": {"value": "many"},
                    "DummyPlugin_small": {"optional": "small"},
                }
            },
            "small",
            [f"scorer.DummyPlugin.value: {NOT_AN_INTEGER}"],
        )

        self.check_invalid(
            "an invalid nested value that the instance table sets must be named "
            "in that table",
            DummyPlugin,
            {
                "scorer": {
                    "DummyPlugin": {"nested": {"name": "base"}},
                    "DummyPlugin_small": {"nested": {"name": 5}},
                }
            },
            "small",
            [f"scorer.DummyPlugin_small.nested.name: {NOT_A_STRING}"],
        )

        self.check_invalid(
            "an invalid nested value that only the base table sets must be named "
            "in the base table, also if the instance table sets its table",
            DummyPlugin,
            {
                "scorer": {
                    "DummyPlugin": {"nested": {"name": 5}},
                    "DummyPlugin_small": {"nested": {"commit": "abc"}},
                }
            },
            "small",
            [f"scorer.DummyPlugin.nested.name: {NOT_A_STRING}"],
        )

        self.check_invalid(
            "an invalid list entry must be named in the table that sets the list",
            ListPlugin,
            {
                "scorer": {
                    "ListPlugin": {"markers": ["sorry"]},
                    "ListPlugin_small": {"markers": ["sorry", 5]},
                }
            },
            "small",
            [f"scorer.ListPlugin_small.markers.1: {NOT_A_STRING}"],
        )

        self.check_invalid(
            "a missing value must be named in the table that sets the table it "
            "is missing from",
            PromptsPlugin,
            {"scorer": {"PromptsPlugin_small": {"prompts": {"split": "train"}}}},
            "small",
            [f"scorer.PromptsPlugin_small.prompts.dataset: {MISSING}"],
        )

        # An instance can be named "None": its table belongs to it alone.
        self.check_invalid(
            "an invalid value of the base table must be named there when there "
            "is no instance",
            DummyPlugin,
            {
                "scorer": {
                    "DummyPlugin": {"value": "many"},
                    "DummyPlugin_None": {"value": 1},
                }
            },
            None,
            [f"scorer.DummyPlugin.value: {NOT_AN_INTEGER}"],
        )

    def test_invalid_values_are_named_by_their_whole_path(self) -> None:
        self.check_invalid(
            "an invalid value in a nested table must be named by its whole path",
            DummyPlugin,
            {"scorer": {"DummyPlugin": {"nested": {"name": 5}}}},
            None,
            [f"scorer.DummyPlugin.nested.name: {NOT_A_STRING}"],
        )

        self.check_invalid(
            "an invalid list entry must be named by its index",
            ListPlugin,
            {"scorer": {"ListPlugin": {"markers": ["sorry", 5]}}},
            None,
            [f"scorer.ListPlugin.markers.1: {NOT_A_STRING}"],
        )

    def test_every_invalid_value_is_reported(self) -> None:
        self.check_invalid(
            "every invalid value must be reported",
            DummyPlugin,
            {"scorer": {"DummyPlugin": {"value": "many", "nested": {"name": 5}}}},
            None,
            [
                f"scorer.DummyPlugin.value: {NOT_AN_INTEGER}",
                f"scorer.DummyPlugin.nested.name: {NOT_A_STRING}",
            ],
        )

        self.check_invalid(
            "every invalid value must be reported, each in the table that sets it",
            DummyPlugin,
            {
                "scorer": {
                    "DummyPlugin": {"value": "many"},
                    "DummyPlugin_small": {"nested": {"name": 5}},
                }
            },
            "small",
            [
                f"scorer.DummyPlugin.value: {NOT_AN_INTEGER}",
                f"scorer.DummyPlugin_small.nested.name: {NOT_A_STRING}",
            ],
        )

    def test_union_member_names_are_left_out_of_the_path(self) -> None:
        for prompts, problems in [
            ({"dataset": 5}, [f"prompts.dataset: {NOT_A_STRING}"]),
            ({"split": "train"}, [f"prompts.dataset: {MISSING}"]),
            (
                [{"dataset": "good.txt"}, {"dataset": 5}],
                [f"prompts.1.dataset: {NOT_A_STRING}"],
            ),
            (
                5,
                [
                    (
                        "prompts: Input should be a valid dictionary or instance "
                        "of SingleDatasetSpecification"
                    ),
                    "prompts: Input should be a valid list",
                ],
            ),
        ]:
            with self.subTest(prompts=prompts):
                self.check_invalid(
                    "an invalid value of a setting that takes one of several types "
                    "must be named by its key path, without pydantic's names of "
                    "the types, and only for the types whose shape the value has",
                    PromptsPlugin,
                    {"scorer": {"PromptsPlugin": {"prompts": prompts}}},
                    None,
                    [f"scorer.PromptsPlugin.{problem}" for problem in problems],
                )

    def test_error_of_the_whole_table_is_named_by_the_table(self) -> None:
        self.check_invalid(
            "an error of the whole table must be named by the table",
            RangePlugin,
            {"scorer": {"RangePlugin": {"low": 2}}},
            None,
            ["scorer.RangePlugin: Value error, low must not be above high"],
        )

        self.check_invalid(
            "an error of an instance's whole table must be named by the instance table",
            RangePlugin,
            {"scorer": {"RangePlugin": {"high": 1}, "RangePlugin_small": {"low": 2}}},
            "small",
            ["scorer.RangePlugin_small: Value error, low must not be above high"],
        )

        self.check_invalid(
            "an error of the whole table must be named by the base table if the "
            "instance has no table",
            RangePlugin,
            {"scorer": {"RangePlugin": {"low": 2}}},
            "small",
            ["scorer.RangePlugin: Value error, low must not be above high"],
        )


if __name__ == "__main__":
    unittest.main()
