# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import importlib
import importlib.util
import inspect
import os
import sys
import types
from pathlib import Path
from types import ModuleType
from typing import (
    Annotated,
    Any,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

from pydantic import BaseModel, ValidationError
from torch import Tensor

from .config import DatasetSpecification, SingleDatasetSpecification, settings_path
from .config import Settings as HereticSettings
from .errors import ConfigurationError, HereticError
from .model import Model
from .utils import Prompt, deep_merge_dicts, load_prompts

T = TypeVar("T")


def get_plugin_namespace(
    model_extra: dict[str, Any] | None,
    namespace: str,
) -> dict[str, Any]:
    """
    Returns the config dict from the `[<namespace>]` TOML table.
    """
    cur: Any = model_extra
    for part in namespace.split("."):
        if not isinstance(cur, dict):
            return {}
        cur = cur.get(part)

    if cur is None:
        return {}
    if not isinstance(cur, dict):
        raise ConfigurationError(
            f"Plugin namespace [{namespace}] must be a table/object, got {type(cur).__name__}"
        )
    return cur


def _table_sets(table: dict[str, Any], path: list[int | str]) -> bool:
    """
    Whether a plugin table sets the value at the path of the merged settings:
    a value in it that is not a table replaces the base table's value whole.
    """
    value: Any = table
    for key in path:
        if not isinstance(value, dict):
            break
        if key not in value:
            return False
        value = value[key]
    return True


def is_builtin_plugin(name: str) -> bool:
    """
    Whether the plugin name refers to a plugin that ships with Heretic.

    Only built-in plugins can be resolved when reproducing a model, so external
    plugins (file paths or third-party import paths) disable the reproducibility
    offer during upload.
    """
    return name.startswith("heretic.")


def load_plugin(
    name: str,
    base_class: type[T],
) -> type[T]:
    """
    Load a plugin class from either a filesystem `.py` file or a fully-qualified Python import path.
    Also checks that the class exists in the module and that it
    subclasses the correct Plugin subclass (e.g Scorer).

    Accepted forms:
    - `path/to/plugin.py:MyPluginClass` (relative or absolute): load `MyPluginClass`
      from that file.
    - `fully.qualified.module.MyPluginClass`: import the module and load the class.

    Raises ConfigurationError if the name is wrong (its form, a file, module or class
    that doesn't exist, the wrong kind of plugin), and HereticError if the plugin
    module fails while it is imported.
    """

    def validate_class(module: ModuleType, class_name: str) -> type[Any]:
        """
        Checks that the module actually exports the class as claimed and returns the class.
        """
        obj = getattr(module, class_name, None)
        if not inspect.isclass(obj):
            raise ConfigurationError(
                f"Plugin '{name}' does not export a class named '{class_name}'"
            )
        return obj

    def import_failure(error: Exception) -> str:
        """
        Returns the message for an error raised while importing the plugin module.
        """
        return f"Error loading plugin '{name}': {type(error).__name__}: {error}"

    def interrupted(error: Exception) -> bool:
        """
        Whether the error was raised while Ctrl+C was being handled. main() takes
        such an error for the interrupt itself, so it must get there as it is.
        """
        return isinstance(error.__context__, KeyboardInterrupt)

    # Common user trap with filepath imports.
    if name.endswith(".py"):
        raise ConfigurationError(
            f"You must append the plugin class name to the filepath '{name}' like this: path/to/plugin.py:ClassName"
        )

    # File path with explicit class name, e.g. "C:\\path\\plugin.py:MyPlugin".
    if ":" in name:
        file_path, class_name = name.rsplit(":", 1)
        if not file_path.endswith(".py") or not class_name:
            raise ConfigurationError(
                f"File-based plugin '{name}' must use the form 'path/to/plugin.py:ClassName'"
            )

        # Not resolved yet, because that fails for a path that no file
        # can have, such as one that contains a null character.
        plugin_path = Path(file_path).absolute()

        # Not Path.is_file(), which raises before Python 3.14 for a path that the
        # system refuses to look up, such as a file name that is too long.
        if not os.path.isfile(plugin_path):
            raise ConfigurationError(
                f"The file '{plugin_path}' of plugin '{name}' does not exist"
            )

        plugin_path = plugin_path.resolve()

        # We're writing directly to the sys.modules dict,
        # so the typical restrictions on module names
        # (no dots, slashes, etc.) don't apply.
        module_name = f"heretic_plugin_{plugin_path}"

        # Reuse already-loaded modules to avoid re-executing the plugin on repeated loads.
        module = sys.modules.get(module_name)
        if module is None:
            spec = importlib.util.spec_from_file_location(module_name, plugin_path)
            if spec is None or spec.loader is None:
                raise ConfigurationError(
                    f"Could not load plugin '{name}' (invalid module spec)"
                )

            module = importlib.util.module_from_spec(spec)

            # Cache before executing to match normal import semantics and allow
            # circular imports. If execution fails, remove the entry.
            sys.modules[module_name] = module
            try:
                spec.loader.exec_module(module)
            except Exception as error:
                sys.modules.pop(module_name, None)
                if interrupted(error):
                    raise
                raise HereticError(import_failure(error)) from error

        plugin_cls = validate_class(module, class_name)
    # Fully-qualified import path, e.g "heretic.scorers.keyword_rate.KeywordRate".
    else:
        # A name without a dot has no module, and one with an empty part,
        # such as a relative name, can't be imported.
        if "." not in name or "" in name.split("."):
            raise ConfigurationError(
                f"Import-based plugin '{name}' must use the form 'fully.qualified.module.ClassName'"
            )
        module_name, class_name = name.rsplit(".", 1)
        try:
            module = importlib.import_module(module_name)
        except Exception as error:
            if interrupted(error):
                raise
            # If the module or one of the packages that contain it doesn't exist,
            # the mistake is in the name. Anything else is a failure of the plugin.
            if isinstance(error, ModuleNotFoundError) and f"{module_name}.".startswith(
                f"{error.name}."
            ):
                raise ConfigurationError(import_failure(error)) from error
            raise HereticError(import_failure(error)) from error
        plugin_cls = validate_class(module, class_name)

    if not issubclass(plugin_cls, base_class):
        raise ConfigurationError(f"Plugin '{name}' must subclass {base_class.__name__}")

    return plugin_cls


class Context:
    """
    Runtime context passed to plugins.
    Acts as a quasi-API for plugins to access Heretic functionality.
    """

    def __init__(self, settings: HereticSettings, model: Model) -> None:
        self._model = model
        self._settings = settings
        self._responses_cache: dict[tuple[tuple[str, str], ...], list[str]] = {}

    def _cache_key(self, prompts: list[Prompt]) -> tuple[tuple[str, str], ...]:
        return tuple((p.system, p.user) for p in prompts)

    def get_responses(self, prompts: list[Prompt]) -> list[str]:
        """Get model responses (cached within this context)."""
        key = self._cache_key(prompts)
        if key not in self._responses_cache:
            self._responses_cache[key] = self._model.get_responses_batched(
                prompts, skip_special_tokens=True
            )
        return self._responses_cache[key]

    def get_logits(self, prompts: list[Prompt]) -> Tensor:
        return self._model.get_logits_batched(prompts)

    def get_residuals(self, prompts: list[Prompt]) -> Tensor:
        return self._model.get_residuals_batched(prompts)

    def get_model(self) -> Model:
        """
        Prefer managed methods (`get_responses` etc.) unless you
        actually need access to the model object.
        """
        return self._model

    def load_prompts(self, specification: DatasetSpecification) -> list[Prompt]:
        return load_prompts(self._settings, specification)


class Plugin:
    """
    Base class for Heretic plugins.

    Plugins may define:
    - `settings: <BaseModelSubclass>` type annotation (recommended)
      Heretic will validate the corresponding config table against it and pass
      an instance as `settings`.
    """

    @property
    def reproducible(self) -> bool:
        """
        Whether runs using this plugin can be reproduced bit-for-bit.

        Set to False if the plugin's behavior is not deterministic or depends on
        state outside the pinned config, for example:
        - It calls an external service (e.g. an LLM judge over the OpenAI API).
        - It reads credentials or config from the environment (env vars, files).
        - It is otherwise non-deterministic (network, wall-clock, unseeded RNG).

        Defaults to False; override to True in your plugin class if the
        above DO NOT apply.

        Note: The plugin can use non-deterministic/external state if the plugin
        evaluates the state during initialization and stores it in its settings
        object in such a way that re-running the plugin with the modified settings
        guarantees identical state. A plugin may also do this after initialization
        (i.e., during execution), but only if setting that state at initialization
        time during a later run results in identical plugin behavior. This can be
        used to perform tasks such as pinning dataset commits, or automatically
        determining batch sizes.
        """
        return False

    def __init__(
        self,
        *,
        heretic_settings: HereticSettings,
        settings: BaseModel | None = None,
    ) -> None:
        # Plugins that declare a settings schema should always receive
        # validated plugin settings from the evaluator.
        settings_model = self.__class__.get_settings_model()
        if settings_model is not None:
            if settings is None:
                raise ValueError(
                    f"{self.__class__.__name__} requires settings to be validated"
                )
            if not isinstance(settings, settings_model):
                raise TypeError(
                    f"{self.__class__.__name__}.settings must be an instance of "
                    f"{settings_model.__name__}"
                )
        self.settings = settings
        self.heretic_settings = heretic_settings

    @classmethod
    def validate_contract(cls) -> None:
        """
        Validate the plugin contract.

        - Plugins must not define a constructor (`__init__`). Initialization is
          handled by `Plugin.__init__` and an optional `init(ctx)` method.
        - Plugin subclasses may define `settings: <BaseModelSubclass>` to declare a settings schema.
        """
        if "__init__" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} must not define __init__(). "
                "Use an optional init(ctx) method for plugin-specific initialization."
            )

    @classmethod
    def get_settings_model(cls) -> type[BaseModel] | None:
        """
        Return the plugin settings model, if present.
        - If the plugin has a `settings: <BaseModelSubclass>` type annotation,
          that type is used as the settings schema.
        - Otherwise: no settings schema.
        """

        def unwrap_settings_type(tp: Any) -> Any:
            """Unwrap `Annotated[T, ...]`."""
            while True:
                origin = get_origin(tp)
                if origin is Annotated:
                    tp = get_args(tp)[0]
                    continue
                return tp

        hints = get_type_hints(cls, include_extras=True)
        annotated = hints.get("settings")
        if annotated is None:
            return None

        model = unwrap_settings_type(annotated)
        origin = get_origin(model)
        if origin in (Union, types.UnionType) and type(None) in get_args(model):
            raise TypeError(
                f"{cls.__name__}.settings must not be Optional; "
                "use a non-optional pydantic.BaseModel subclass (e.g. `settings: Settings`)."
            )
        if not isinstance(model, type) or not issubclass(model, BaseModel):
            raise TypeError(
                f"{cls.__name__}.settings must be annotated with a pydantic.BaseModel subclass"
            )
        return model

    @classmethod
    def get_settings_raw(
        cls,
        model_extra: dict[str, Any] | None,
        top_namespace: str,
        instance_name: str | None,
        allow_unknown_keys: bool = False,
    ) -> dict[str, Any]:
        """
        Build the raw settings dict for a plugin class and optional instance.

        Config rules:
        - Base settings live in `[<top_namespace>.ClassName]` (applies to all instances).
        - Instance overrides live in `[<top_namespace>.ClassName_<instance_name>]` (preferred).
        - Only keys that exist in the plugin Settings schema are merged/validated.
          Any other key is a ConfigurationError that names it, unless `allow_unknown_keys`
          is set (for settings stored by Heretic), in which case it is left out.
        """
        settings_model = cls.get_settings_model()
        if settings_model is None:
            # No settings schema: nothing to merge/validate.
            return {}

        class_name = cls.__name__

        namespaces = [f"{top_namespace}.{class_name}"]
        if instance_name:
            namespaces.append(f"{top_namespace}.{class_name}_{instance_name}")

        merged_settings: dict[str, Any] = {}
        allowed_keys = set(settings_model.model_fields.keys())
        unknown_keys = []

        for namespace in namespaces:
            raw_table = get_plugin_namespace(model_extra, namespace)
            unknown_keys += [
                f"{namespace}.{k}" for k in raw_table if k not in allowed_keys
            ]
            filtered = {k: v for k, v in raw_table.items() if k in allowed_keys}
            merged_settings = deep_merge_dicts(merged_settings, filtered)

        if unknown_keys and not allow_unknown_keys:
            raise ConfigurationError(
                "Invalid plugin settings: "
                + "; ".join(
                    f"{key}: Extra inputs are not permitted" for key in unknown_keys
                )
            )

        return merged_settings

    @classmethod
    def validate_settings(
        cls,
        model_extra: dict[str, Any] | None,
        top_namespace: str,
        instance_name: str | None,
        allow_unknown_keys: bool = False,
    ) -> BaseModel | None:
        """
        Validates the settings of this plugin class and optional instance,
        as `get_settings_raw` reads them.

        - If a settings model is present: returns an instance of that model.
        - Otherwise returns None.

        Raises ConfigurationError if a value is invalid, naming its table and key.
        """
        settings_model = cls.get_settings_model()
        if settings_model is None:
            return None

        raw_settings = cls.get_settings_raw(
            model_extra, top_namespace, instance_name, allow_unknown_keys
        )
        try:
            return settings_model.model_validate(raw_settings)
        except ValidationError as error:
            table = f"{top_namespace}.{cls.__name__}"
            instance_table = f"{table}_{instance_name}"
            instance = (
                get_plugin_namespace(model_extra, instance_table)
                if instance_name
                else {}
            )
            located = []
            for details in error.errors():
                found = settings_path(raw_settings, details["loc"])
                # The key of a missing value is not in the settings.
                missing = details["loc"][-1:] if details["type"] == "missing" else ()
                # A value is named in the instance table if that table sets it,
                # a missing value if that table sets the table it is missing from.
                owner = (
                    instance_table
                    if instance and _table_sets(instance, found)
                    else table
                )
                located.append(([*found, *missing], owner, details["msg"]))
            problems = [
                f"{'.'.join(map(str, [owner, *path]))}: {message}"
                for path, owner, message in located
                # pydantic reports each member of a union that the value doesn't
                # match. When one member's error is inside the value, the value has
                # that member's shape: the others' errors about the whole value
                # are left out.
                if not any(
                    len(other) > len(path) and other[: len(path)] == path
                    for other, _, _ in located
                )
            ]
            raise ConfigurationError(
                f"Invalid plugin settings: {'; '.join(problems)}"
            ) from error

    def write_settings_to_config(
        self,
        top_namespace: str,
        instance_name: str | None,
    ) -> None:
        """
        Write the plugin's effective (validated) settings back into
        `heretic_settings.model_extra`, under the same namespace from which
        the raw settings were read.
        """
        if self.settings is None:
            return

        class_name = self.__class__.__name__
        key = class_name if not instance_name else f"{class_name}_{instance_name}"

        # Settings uses extra="allow", so model_extra is always a dictionary.
        extra = cast(dict[str, Any], self.heretic_settings.model_extra)
        namespace: dict[str, Any] = extra.setdefault(top_namespace, {})

        namespace[key] = self.settings.model_dump()

    def get_dataset_specifications(self) -> list[DatasetSpecification]:
        """
        Collect the dataset specifications declared in the settings
        of the plugin.
        """
        if self.settings is None:
            return []
        specifications = []
        for value in dict(self.settings).values():
            if isinstance(value, SingleDatasetSpecification) or (
                isinstance(value, list)
                and len(value) > 0
                and isinstance(value[0], SingleDatasetSpecification)
            ):
                specifications.append(value)
        return specifications

    def init(self, ctx: Context) -> None:
        """
        Runs before the plugin's main functionality.

        Override this in subclasses to do one-time setup (e.g. load prompts, compute
        baselines).
        """
        return
