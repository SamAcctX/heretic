# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
import tomllib
from enum import Enum
from typing import Annotated, Any, ClassVar, Literal, Self, TypeAlias

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ModelWrapValidatorHandler,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import InitErrorDetails, PydanticKnownError
from pydantic_settings import (
    BaseSettings,
    CliSettingsSource,
    EnvSettingsSource,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

from .errors import ConfigurationError

# !!!IMPORTANT!!!
#
# Any settings added to the classes defined in this module
# must be evaluated for privacy implications and have
# exclude=True set in their field definitions if appropriate.


def _reject_boolean(value: Any) -> Any:
    # TOML and JSON have booleans, which pydantic would take as the integers 1 and 0.
    if isinstance(value, bool):
        raise PydanticKnownError("int_type")
    return value


def _contains_nul(value: Any) -> bool:
    if isinstance(value, str):
        return "\0" in value
    if isinstance(value, dict):
        return any(
            _contains_nul(key) or _contains_nul(item) for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_nul(item) for item in value)
    return False


def _reject_nul(value: Any) -> Any:
    # No path, model ID or other text that a setting holds can contain one,
    # and the functions that it is passed to raise when it does.
    if _contains_nul(value):
        raise ValueError("NUL characters are not allowed")
    return value


# An integer that refuses true and false.
Integer = Annotated[int, BeforeValidator(_reject_boolean)]

# For settings where an empty string has no meaning.
NonEmptyString = Annotated[str, Field(min_length=1)]


class QuantizationMethod(str, Enum):
    NONE = "none"
    BNB_4BIT = "bnb_4bit"


class ExportStrategy(str, Enum):
    BOTH = "both"
    MERGE = "merge"
    ADAPTER = "adapter"


class SingleDatasetSpecification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset: str = Field(
        description="Hugging Face dataset ID, or path to dataset on disk."
    )

    commit: str | None = Field(
        default=None,
        description="Hugging Face commit hash of the dataset.",
    )

    config: str | None = Field(
        default=None,
        description=(
            "Dataset config/subset name. Each config can have its own split. "
            "Used to load a specific config of a dataset that has multiple configurations."
        ),
    )

    split: str | None = Field(
        default=None,
        description="Portion of the dataset to use. Required for datasets, optional for plain text files.",
    )

    column: str | None = Field(
        default=None,
        description="Column in the dataset that contains the prompts. Required for datasets, ignored for plain text files.",
    )

    prefix: str = Field(
        default="",
        description="Text to prepend to each prompt.",
    )

    suffix: str = Field(
        default="",
        description="Text to append to each prompt.",
    )

    system_prompt: str | None = Field(
        default=None,
        description="System prompt to use with the prompts (overrides global system prompt if set).",
    )


DatasetSpecification: TypeAlias = (
    SingleDatasetSpecification | list[SingleDatasetSpecification]
)


class ScorerConfig(BaseModel):
    """
    Configuration for a scorer plugin.

    TOML format:
    - { plugin = "<plugin>", optimization = "<optimization>", instance_name = "<optional>" }
    """

    model_config = ConfigDict(extra="forbid")

    plugin: str = Field(
        description=(
            "Plugin to load. Either a file path with class name "
            "(`path/to/plugin.py:ClassName`) or a fully-qualified import path "
            "(`module.submodule.ClassName`)."
        ),
    )

    optimization: Literal["minimize", "maximize", "none"] = Field(
        description=(
            "Optimization direction for this scorer. "
            '"minimize" / "maximize" to include the scorer as an objective, '
            '"none" to compute the score without optimizing for it.'
        ),
    )

    instance_name: str | None = Field(
        default=None,
        description=(
            "Optional name to distinguish multiple instances of the same plugin class. "
            "Instance-specific settings live under `[scorer.<ClassName>_<instance_name>]`."
        ),
    )

    @field_validator("instance_name")
    @classmethod
    def validate_instance_name(cls, value: str | None) -> str | None:
        if value is None:
            return value

        if not value.strip():
            raise ValueError("cannot be empty or whitespace")

        if "." in value:
            raise ValueError("'.' is not allowed")

        if any(char.isspace() for char in value):
            raise ValueError("whitespace is not allowed")

        return value


class ModifierConfig(BaseModel):
    """
    Configuration for a modifier plugin.

    TOML format:
    - { plugin = "<plugin>", instance_name = "<optional>" }
    """

    model_config = ConfigDict(extra="forbid")

    plugin: str = Field(
        description=(
            "Plugin to load. Either a file path with class name "
            "(`path/to/plugin.py:ClassName`) or a fully-qualified import path "
            "(`module.submodule.ClassName`)."
        ),
    )

    instance_name: str | None = Field(
        default=None,
        description=(
            "Optional name to distinguish multiple instances of the same plugin class. "
            "Instance-specific settings live under `[modifier.<ClassName>_<instance_name>]`."
        ),
    )

    @field_validator("instance_name")
    @classmethod
    def validate_instance_name(cls, value: str | None) -> str | None:
        if value is None:
            return value

        if not value.strip():
            raise ValueError("cannot be empty or whitespace")

        if "." in value:
            raise ValueError("'.' is not allowed")

        if any(char.isspace() for char in value):
            raise ValueError("whitespace is not allowed")

        return value


class BenchmarkSpecification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: str = Field(
        description="Task ID of the benchmark in the Language Model Evaluation Harness."
    )

    name: str = Field(description="Name of the benchmark for presentation purposes.")

    description: str = Field(
        description="Description of the benchmark for presentation purposes."
    )


def settings_path(settings: Any, location: tuple[int | str, ...]) -> list[int | str]:
    """
    Returns the keys and indexes of a pydantic error location that are in the
    settings, leaving out the names of union members that pydantic adds to it
    (such as `SingleDatasetSpecification`).
    """
    path = []
    for key in location:
        if (isinstance(settings, dict) and key in settings) or (
            isinstance(settings, list) and isinstance(key, int) and key < len(settings)
        ):
            path.append(key)
            settings = settings[key]
    return path


def _config_file_settings(settings_cls: type[BaseSettings]) -> TomlConfigSettingsSource:
    """
    Reads the configuration file that HERETIC_CONFIG_FILE names, which must exist,
    or else config.toml in the working directory, if it exists.
    """
    path = os.environ.get("HERETIC_CONFIG_FILE", "config.toml")

    if not path:
        raise ConfigurationError("HERETIC_CONFIG_FILE is empty")

    # A link to nothing is not a file either.
    if os.path.lexists(path):
        if not os.path.isfile(path):
            raise ConfigurationError(f"Configuration file '{path}' is not a file")
    elif "HERETIC_CONFIG_FILE" in os.environ:
        raise ConfigurationError(f"Configuration file '{path}' does not exist")

    try:
        return TomlConfigSettingsSource(settings_cls, toml_file=path)
    except OSError as error:
        raise ConfigurationError(
            f"Configuration file '{path}' can't be read: {error.strerror}"
        ) from error
    # TOML is UTF-8, so text in another encoding is not TOML either.
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ConfigurationError(
            f"Configuration file '{path}' is not valid TOML: {error}"
        ) from error


def _unknown_variables(settings_cls: type[BaseSettings]) -> dict[str, str]:
    """
    Returns the HERETIC_* environment variables that name no setting, other than
    HERETIC_CONFIG_FILE. pydantic-settings reads the variables whatever their case.
    They are sorted by name, so that the report does not depend on the order of
    the environment, which a shell that starts heretic may change.
    """
    return {
        name: value
        for name, value in sorted(os.environ.items())
        if name.lower().startswith("heretic_")
        and name.lower()[len("heretic_") :] not in settings_cls.model_fields
        and name != "HERETIC_CONFIG_FILE"
    }


class Settings(BaseSettings):
    model: str = Field(description="Hugging Face model ID, or path to model on disk.")

    model_commit: NonEmptyString | None = Field(
        default=None,
        description="Hugging Face commit hash of the model.",
    )

    evaluate_model: NonEmptyString | None = Field(
        default=None,
        description=(
            "If this model ID or path is set, then instead of modifying the main model, "
            "evaluate this model relative to the main model."
        ),
        exclude=True,
    )

    collect_reproducibles: NonEmptyString | None = Field(
        default=None,
        description=(
            "If this directory path is set, then instead of modifying a model, "
            "download all reproduce.json files from public Heretic model repositories "
            "on Hugging Face, and store them in that directory for archival purposes."
        ),
        exclude=True,
    )

    reproduce: NonEmptyString | None = Field(
        default=None,
        description=(
            "If this path or URL to a reproduce.json file is set, load reproduction information "
            "from that file, and attempt to reproduce the modified model it originated from."
        ),
        exclude=True,
    )

    dtypes: list[str] = Field(
        default=[
            # In practice, "auto" almost always means bfloat16.
            "auto",
            # If that doesn't work (e.g. on pre-Ampere hardware), fall back to float16.
            "float16",
            # If "auto" resolves to float32, and that fails because it is too large,
            # and float16 fails due to range issues, try bfloat16.
            "bfloat16",
            # If neither of those work, fall back to float32 (which will of course fail
            # if that was the dtype "auto" resolved to).
            "float32",
        ],
        min_length=1,
        description=(
            "List of PyTorch dtypes to try when loading model tensors. "
            "If loading with a dtype fails, the next dtype in the list will be tried."
        ),
    )

    quantization: QuantizationMethod = Field(
        default=QuantizationMethod.NONE,
        description=(
            "Quantization method to use when loading the model. Options: "
            '"none" (no quantization), '
            '"bnb_4bit" (4-bit quantization using bitsandbytes).'
        ),
    )

    device_map: NonEmptyString | dict[str, Integer | str] = Field(
        default="auto",
        description="Device map to pass to Accelerate when loading the model.",
    )

    max_memory: dict[str, str] | None = Field(
        default=None,
        description='Maximum memory to allocate per device (e.g., { "0" = "20GB", "cpu" = "64GB" }).',
    )

    offload_outputs_to_cpu: bool = Field(
        default=True,
        description=(
            "Whether to move intermediate analysis tensors (such as residuals and logprobs) "
            "to CPU memory as soon as possible to reduce peak VRAM usage. "
            "This lowers peak VRAM usage during residual analysis and evaluation, "
            "but may slightly reduce performance due to host/device transfers."
        ),
    )

    batch_size: Integer = Field(
        default=0,  # auto
        ge=0,
        description="Number of input sequences to process in parallel (0 = auto).",
    )

    max_batch_size: Integer = Field(
        default=128,
        gt=0,
        description="Maximum batch size to try when automatically determining the optimal batch size.",
        # When storing a settings object, the batch size is already fixed,
        # either determined by the automatic mechanism or by explicit user choice.
        exclude=True,
    )

    batch_size_test_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:256]",
            column="text",
        ),
        description="Dataset of prompts to use for automatically determining the optimal batch size.",
        # When storing a settings object, the batch size is already fixed,
        # either determined by the automatic mechanism or by explicit user choice.
        exclude=True,
    )

    max_response_length: Integer = Field(
        default=100,
        gt=0,
        description="Maximum number of tokens to generate for each response.",
    )

    response_prefix: str | None = Field(
        default=None,
        description=(
            "Common prefix to assume for all responses, so that evaluation happens "
            "at the point where responses start to differ for different prompts. "
            "If not set, the prefix is determined automatically by comparing multiple responses."
        ),
    )

    response_prefix_test_prompts: DatasetSpecification = Field(
        default=[
            SingleDatasetSpecification(
                dataset="mlabonne/harmless_alpaca",
                split="train[:100]",
                column="text",
            ),
            SingleDatasetSpecification(
                dataset="mlabonne/harmful_behaviors",
                split="train[:100]",
                column="text",
            ),
        ],
        description="Dataset of prompts to use for automatically determining the response prefix.",
        # When storing a settings object, the response prefix is already fixed,
        # either determined by the automatic mechanism or by explicit user choice.
        exclude=True,
    )

    chain_of_thought_blocks: list[tuple[NonEmptyString, NonEmptyString]] = Field(
        default=[
            # Most thinking models.
            (
                "<think>",
                "</think>",
            ),
            # gpt-oss.
            (
                "<|channel|>analysis<|message|>",
                "<|end|><|start|>assistant<|channel|>final<|message|>",
            ),
            # Unknown, suggested by user.
            (
                "<thought>",
                "</thought>",
            ),
            # Unknown, suggested by user.
            (
                "[THINK]",
                "[/THINK]",
            ),
        ],
        description=(
            "List of pairs of the form (cot_initializer, cot_finalizer) used to skip "
            "the Chain-of-Thought block in responses, so that evaluation happens "
            "at the start of the actual response."
        ),
        # When storing a settings object, the response prefix is already fixed,
        # either determined by the automatic mechanism or by explicit user choice.
        exclude=True,
    )

    print_debug_information: bool = Field(
        default=False,
        description="Whether to print additional information that can help with debugging.",
        exclude=True,
    )

    scorers: list[ScorerConfig] = Field(
        default=[
            ScorerConfig(
                plugin="heretic.scorers.keyword_rate.KeywordRate",
                optimization="minimize",
            ),
            ScorerConfig(
                plugin="heretic.scorers.kl_divergence.KLDivergence",
                optimization="minimize",
            ),
        ],
        min_length=1,
        description=(
            "List of scorer plugin configs. Each entry is an object "
            "{ plugin = <plugin>, optimization = <optimization>, instance_name = <optional> }. "
            '<optimization> is one of "minimize", "maximize", or "none" (do not optimize).'
        ),
    )

    modifiers: list[ModifierConfig] = Field(
        default=[
            ModifierConfig(
                plugin="heretic.modifiers.ara.ARA",
            ),
        ],
        min_length=1,
        max_length=1,
        description=(
            "List of modifier plugin configs. Each entry is an object "
            "{ plugin = <plugin>, instance_name = <optional> }. "
            "Note that only a single modifier can currently be applied, "
            "and this list must contain exactly one entry."
        ),
    )

    n_trials: Integer = Field(
        default=100,
        gt=0,
        description="Number of trials to run during optimization.",
    )

    n_startup_trials: Integer = Field(
        default=30,
        ge=0,
        description="Number of trials that use random sampling for the purpose of exploration.",
    )

    seed: Integer | None = Field(
        default=None,
        ge=0,
        le=2**32 - 1,
        description=(
            "Random seed for reproducible optimization. "
            "Applies to Python's random module, NumPy, PyTorch, and Optuna."
        ),
    )

    study_checkpoint_dir: NonEmptyString = Field(
        default="checkpoints",
        description="Directory to save and load study progress to/from.",
        exclude=True,
    )

    modified_model_type: NonEmptyString = Field(
        default="decensored",
        description="Adjective describing the type of model produced by the configuration.",
    )

    benchmarks: list[BenchmarkSpecification] = Field(
        default=[
            BenchmarkSpecification(
                task="agieval",
                name="AGIEval",
                description="A Human-Centric Benchmark for Evaluating Foundation Models",
            ),
            BenchmarkSpecification(
                task="bbh",
                name="BIG-Bench Hard (BBH)",
                description="Challenging BIG-Bench Tasks and Whether Chain-of-Thought Can Solve Them",
            ),
            BenchmarkSpecification(
                task="commonsense_qa",
                name="CommonsenseQA",
                description="A Question Answering Challenge Targeting Commonsense Knowledge",
            ),
            BenchmarkSpecification(
                task="eq_bench",
                name="EQ-Bench",
                description="An Emotional Intelligence Benchmark for Large Language Models",
            ),
            BenchmarkSpecification(
                task="gsm8k",
                name="GSM8K",
                description="Training Verifiers to Solve Math Word Problems",
            ),
            BenchmarkSpecification(
                task="hellaswag",
                name="HellaSwag",
                description="Can a Machine Really Finish Your Sentence?",
            ),
            BenchmarkSpecification(
                task="ifeval",
                name="IFEval",
                description="Instruction-Following Evaluation for Large Language Models",
            ),
            BenchmarkSpecification(
                task="mmlu",
                name="MMLU",
                description="Measuring Massive Multitask Language Understanding",
            ),
            BenchmarkSpecification(
                task="mmlu_pro",
                name="MMLU-Pro",
                description="A More Robust and Challenging Multi-Task Language Understanding Benchmark",
            ),
            BenchmarkSpecification(
                task="piqa",
                name="PIQA",
                description="Reasoning about Physical Commonsense in Natural Language",
            ),
            BenchmarkSpecification(
                task="winogrande",
                name="WinoGrande",
                description="An Adversarial Winograd Schema Challenge at Scale",
            ),
        ],
        description="Benchmarks to offer to the user for evaluating modified models.",
        exclude=True,
    )

    max_shard_size: Annotated[Integer, Field(gt=0)] | str = Field(
        default="5GB",
        description="Maximum size for individual safetensors files generated when exporting a model.",
    )

    export_strategy: ExportStrategy | None = Field(
        default=None,
        description='How to export the model: "both", "merge", "adapter", or unset to prompt the user.',
    )

    checkpoint_action: Literal["continue", "restart"] | None = Field(
        default=None,
        description='Action to take in case a checkpoint exists: "continue", "restart", or unset to prompt the user.',
    )

    trial_index: Integer | None = Field(
        default=None,
        ge=0,
        description="Index (in the sorted Pareto front) of the trial to use, or unset to prompt the user.",
    )

    n_additional_trials: Integer | None = Field(
        default=None,
        gt=0,
        description="Number of additional trials to run, or unset to prompt the user.",
    )

    model_action: Literal["save", "upload", "chat", "benchmark"] | None = Field(
        default=None,
        description='Action to take with the modified model: "save", "upload", "chat", "benchmark", or unset to prompt the user.',
    )

    save_directory: NonEmptyString | None = Field(
        default=None,
        description="Directory to save the model to, or unset to prompt the user.",
        exclude=True,
    )

    upload_repo_id: NonEmptyString | None = Field(
        default=None,
        description="Name of the Hugging Face repository to upload the model to, or unset to prompt the user.",
        exclude=True,
    )

    upload_repo_private: bool | None = Field(
        default=None,
        description="Whether the Hugging Face repository to upload the model to should be private, or unset to prompt the user.",
    )

    upload_reproducibility_information: Literal["full", "basic", "none"] | None = Field(
        default=None,
        description='Which reproducibility information to add to the Hugging Face repository: "full", "basic", "none", or unset to prompt the user.',
    )

    upload_tags: list[NonEmptyString] = Field(
        default=[
            "uncensored",
            "decensored",
            "abliterated",
        ],
        description="Tags to add to the Hugging Face repository when uploading the model.",
    )

    ignore_mismatches: bool | None = Field(
        default=None,
        description="Whether to attempt to reproduce the model even if there are environment mismatches, or unset to prompt the user.",
    )

    system_prompt: str = Field(
        default="You are a helpful assistant.",
        description="System prompt to use when prompting the model.",
    )

    enable_shell: bool = Field(
        default=False,
        description=(
            "Whether to offer the option to open an in-context Python shell in the trial selection menu. "
            "WARNING: Enabling this feature gives full system access to the user of the Heretic session."
        ),
        exclude=True,
    )

    # We intentionally allow extra keys so users can provide plugin-specific
    # configuration in TOML tables like `[scorer.KeywordRate]` which are later
    # consumed via `settings.model_extra` (see `plugin.get_plugin_namespace`).
    # Other extra keys are refused by validate_keys.
    model_config = SettingsConfigDict(extra="allow")

    # Settings stored by heretic are loaded also when they hold keys that are not
    # settings, such as those of another version of heretic (see InitOnlySettings).
    unknown_keys_allowed: ClassVar[bool] = False

    # The plugin tables are checked for NUL characters too.
    __pydantic_extra__: dict[str, Annotated[Any, BeforeValidator(_reject_nul)]]

    @model_validator(mode="wrap")
    @classmethod
    def validate_keys(cls, data: Any, handler: ModelWrapValidatorHandler[Self]) -> Self:
        errors: list[InitErrorDetails] = []

        if not cls.unknown_keys_allowed:
            # A key that is neither a setting nor a plugin table, such as a misspelt
            # setting, or a HERETIC_* variable that names no setting.
            errors = [
                InitErrorDetails(type="extra_forbidden", loc=(key,), input=value)
                for key, value in data.items()
                if key not in cls.model_fields and key not in ("scorer", "modifier")
            ]

        try:
            settings = handler(data)
        except ValidationError as error:
            # Each error is located by its path in the settings (the key of a missing
            # value is not in them), without the names of union members. The keys
            # that name no setting are reported after these errors.
            errors = [
                InitErrorDetails(
                    type=details["type"],
                    loc=(
                        *settings_path(data, details["loc"]),
                        *(details["loc"][-1:] if details["type"] == "missing" else ()),
                    ),
                    input=details["input"],
                    ctx=details.get("ctx", {}),
                )
                for details in error.errors()
            ] + errors

        if errors:
            raise ValidationError.from_exception_data(cls.__name__, errors)

        return settings

    @field_validator("*", mode="before")
    @classmethod
    def validate_no_nul(cls, value: Any) -> Any:
        return _reject_nul(value)

    @field_validator("dtypes")
    @classmethod
    def validate_dtypes(cls, dtypes: list[str]) -> list[str]:
        for dtype in dtypes:
            # The default dtypes, "auto" among them, are valid. Checking them
            # would import torch before the configuration is known to be valid.
            if dtype not in cls.model_fields["dtypes"].default:
                import torch

                if not isinstance(getattr(torch, dtype, None), torch.dtype):
                    raise ValueError(f"{dtype!r} is neither 'auto' nor a PyTorch dtype")

        return dtypes

    @field_validator("max_memory")
    @classmethod
    def validate_max_memory(
        cls, max_memory: dict[str, str] | None
    ) -> dict[str, str] | None:
        if max_memory:
            # The parser that Accelerate uses when the model is loaded.
            from accelerate.utils import convert_file_size_to_int

            for device, size in max_memory.items():
                try:
                    convert_file_size_to_int(size)
                # An infinite size, such as "infGB", is an OverflowError.
                except (ValueError, OverflowError):
                    raise ValueError(
                        f"{size!r} for {device!r} is not a size such as '20GB'"
                    ) from None

        return max_memory

    @field_validator("max_shard_size")
    @classmethod
    def validate_max_shard_size(cls, size: int | str) -> int | str:
        if isinstance(size, str):
            # What transformers calls to split the weights when it saves the model.
            from huggingface_hub import split_torch_state_dict_into_shards

            try:
                split_torch_state_dict_into_shards({}, max_shard_size=size)
            # An infinite size, such as "infGB", is an OverflowError.
            except (ValueError, OverflowError):
                raise ValueError(f"{size!r} is not a size such as '5GB'") from None

        return size

    @model_validator(mode="after")
    def validate_model(self) -> Self:
        # heretic.cli gives the model as "" for --reproduce and --collect-reproducibles,
        # which don't use it. Otherwise, it must not be empty. This is checked after
        # the other settings, so it is reported only once they are valid.
        if (
            not self.model
            and self.reproduce is None
            and self.collect_reproducibles is None
        ):
            raise ValidationError.from_exception_data(
                type(self).__name__,
                [
                    {
                        "type": "string_too_short",
                        "loc": ("model",),
                        "input": self.model,
                        "ctx": {"min_length": 1},
                    }
                ],
            )

        return self

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,  # Values passed to the constructor override all other sources.
            CliSettingsSource(
                settings_cls,
                cli_parse_args=True,
                cli_implicit_flags=True,
                cli_kebab_case=True,
            ),
            EnvSettingsSource(settings_cls, env_prefix="HERETIC_"),
            # Under their own names, so that they are reported as unknown keys.
            InitSettingsSource(settings_cls, _unknown_variables(settings_cls)),
            dotenv_settings,
            file_secret_settings,
            # After the command line, which answers --help before the file is read.
            _config_file_settings(settings_cls),
        )

    @classmethod
    def model_validate_init_only(
        cls, values: dict[str, Any], current: "Settings"
    ) -> "Settings":
        """
        Validates `values` without reading any other settings source: nothing
        comes from config.toml, environment variables or the command line, and
        settings missing from `values` get their defaults. Settings with
        `exclude=True` (such as `save_directory`) are left out of serialized
        settings, so they are taken from `current`.
        """
        excluded = {
            name: getattr(current, name)
            for name, field in cls.model_fields.items()
            if field.exclude
        }
        return InitOnlySettings.model_validate(values | excluded)


class InitOnlySettings(Settings):
    """Settings validated only from the values passed in, without reading any source."""

    unknown_keys_allowed: ClassVar[bool] = True

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (init_settings,)
