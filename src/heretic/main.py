# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import os
import sys

# Before torch: heretic.cli sets the environment variables that torch reads.
from .cli import load_settings
from .config import Settings

# FIXME: Rich progress bars are currently disabled because of rendering issues
#        when used from multiple threads in parallel (e.g. by huggingface_hub).
"""
from .progress import patch_tqdm

# This patches tqdm class definitions, which must happen
# before any other module imports tqdm.
patch_tqdm()
"""

import gc
import json
import logging
import math
import random
import re
import time
import warnings
from os.path import commonprefix
from pathlib import Path
from typing import Any, cast

import huggingface_hub
import IPython
import lm_eval
import numpy as np
import optuna
import questionary
import rich.traceback
import torch
import transformers
from huggingface_hub import HfApi, ModelCard, ModelCardData
from huggingface_hub.errors import HFValidationError
from lm_eval.models.huggingface import HFLM
from optuna import Study, Trial, TrialPruned
from optuna.exceptions import ExperimentalWarning
from optuna.samplers import TPESampler
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock
from optuna.trial import FrozenTrial, TrialState, create_trial
from peft import PeftModel
from pydantic import ValidationError
from questionary import Choice, Style
from rich.markup import escape
from rich.table import Table
from rich.text import Text
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast
from transformers.utils import PushToHubMixin

from .config import (
    DatasetSpecification,
    ExportStrategy,
    QuantizationMethod,
)
from .errors import ConfigurationError, HereticError, exit_with_error
from .evaluator import Evaluator
from .model import Model, get_model_class
from .modifier import load_and_init_modifiers
from .plugin import Context, is_builtin_plugin
from .reproduce import (
    check_environment,
    collect_reproducibles,
    invalid_reproduction_information,
    load_reproduction_information,
)
from .system import empty_cache, get_accelerator_info
from .utils import (
    ask_if_unset,
    format_dataset_specification,
    format_duration,
    format_exception,
    get_file_sha256,
    get_readme_intro,
    is_dataset_specification_reproducible,
    is_hf_path,
    iter_single_datasets,
    load_prompts,
    print,
    print_memory_usage,
    upload_reproduce_folder,
)

# The objects created by the imports above live as long as the process. Freezing them
# keeps every garbage collection (empty_cache() runs two) from walking them again.
gc.freeze()


def obtain_export_strategy(
    settings: Settings,
    model: Model,
) -> ExportStrategy | None:
    """
    Gets the export strategy from settings or prompts the user.
    Provides info to the user if the model is quantized on memory use.
    Returns an export strategy, or None if cancelled.
    """

    if (
        settings.quantization == QuantizationMethod.BNB_4BIT
        and settings.export_strategy is None
    ):
        print()
        print(
            "The model was loaded with quantization. Merging requires reloading the base model."
        )
        print(
            "[yellow]WARNING: CPU merging requires dequantizing the entire model to system RAM.[/]"
        )
        print("[yellow]This can lead to system freezes if you run out of memory.[/]")

        try:
            # Estimate memory requirements by loading the model structure on the "meta" device.
            # This doesn't consume actual RAM but allows us to inspect the parameter count/dtype.
            #
            # Suppress warnings during meta device loading (e.g., "Some weights were not initialized").
            # These are expected and harmless since we're only inspecting model structure, not running inference.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                meta_model = get_model_class(settings.model).from_pretrained(
                    settings.model,
                    device_map="meta",
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True
                    if settings.model in model.trusted_models
                    else None,
                    **model.revision_kwargs,
                )
                footprint_bytes = meta_model.get_memory_footprint()
                footprint_gb = footprint_bytes / (1024**3)
                print(
                    f"[yellow]Estimated RAM required (excluding overhead): [bold]~{footprint_gb:.2f} GB[/][/]"
                )
        except Exception:
            # Fallback if meta loading fails (e.g. owing to custom model code
            # or bitsandbytes quantization config issues on the meta device).
            print(
                "[yellow]Rule of thumb: You need approximately 3x the parameter count in GB RAM.[/]"
            )
            print(
                "[yellow]Example: A 27B model requires ~80GB RAM. A 70B model requires ~200GB RAM.[/]"
            )

        print()

    return ask_if_unset(
        settings.export_strategy,
        questionary.select(
            "How do you want to export the model?",
            choices=[
                Choice(
                    title="Export both the LoRA adapter and the merged model"
                    + (
                        ""
                        if settings.quantization == QuantizationMethod.NONE
                        else " (requires sufficient RAM)"
                    ),
                    value=ExportStrategy.BOTH,
                ),
                Choice(
                    title="Merge the LoRA adapter and export the full model only"
                    + (
                        ""
                        if settings.quantization == QuantizationMethod.NONE
                        else " (requires sufficient RAM)"
                    ),
                    value=ExportStrategy.MERGE,
                ),
                Choice(
                    title="Export the LoRA adapter only (can be merged later)",
                    value=ExportStrategy.ADAPTER,
                ),
            ],
            style=Style([("highlighted", "reverse")]),
        ),
        "export_strategy",
    )


def _decide_what_to_export(strategy: ExportStrategy) -> tuple[bool, bool]:
    """
    Decide which files a chosen export strategy should produce.

    The both strategy produces both files, and callers must export
    the adapter before the merged model because merging deletes the
    separate LoRA weights from the memory. The merge strategy produces
    only the merged model and the adapter strategy produces only the
    adapter.

    Args:
        strategy: The chosen export strategy.

    Returns:
        A tuple of two booleans. The first value says whether to export
        the LoRA adapter and the second value says whether to export
        the full merged model.
    """
    return (
        strategy in (ExportStrategy.ADAPTER, ExportStrategy.BOTH),
        strategy in (ExportStrategy.MERGE, ExportStrategy.BOTH),
    )


def get_journal_problem(path: str) -> str | None:
    """
    Returns what keeps the journal file at the given path from being used,
    or None if each of its lines is a complete JSON document.

    Optuna reports a broken line only when another line follows it, because
    another process might still be writing it. A journal whose last line is
    broken is therefore read without an error, and the next entry is appended
    to that line, after which the file can't be read at all.
    """
    with open(path, "rb") as file:
        for number, line in enumerate(file, 1):
            if not line.endswith(b"\n"):
                return f"line {number}, the last one, is cut off."

            try:
                json.loads(line)
            except ValueError:
                return f"line {number} is not valid JSON."

    return None


def count_complete_trials(study: Study) -> int:
    """
    Returns how many trials of the study ran to the end. A trial that was
    interrupted (by Ctrl+C or by the end of the program) or that failed
    is not among them.
    """
    return len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)))


def run(settings: Settings):
    if settings.collect_reproducibles is not None:
        collect_reproducibles(settings.collect_reproducibles)
        return

    reproduction_mode = settings.reproduce is not None

    if settings.reproduce is not None:
        print(f"Loading reproduction information from [bold]{settings.reproduce}[/]...")
        # FIXME: "Reproduction"/"reproducibility" name inconsistency!
        reproduction_information = load_reproduction_information(settings.reproduce)

        if not check_environment(settings, reproduction_information):
            # Choosing "Exit program" in the menu is not a failure.
            if settings.ignore_mismatches is False:
                raise HereticError(
                    "The reproduction was not attempted, because the environment "
                    "differs from the original one, and ignore_mismatches is false."
                )

            return

        print()

        try:
            settings = Settings.model_validate_init_only(
                reproduction_information["settings"], settings
            )
        except ValidationError as error:
            raise invalid_reproduction_information(
                settings.reproduce, error, "settings"
            ) from error

    if settings.seed is None:
        settings.seed = random.randint(0, 2**32 - 1)

    transformers.set_seed(settings.seed)

    print(get_accelerator_info())

    if settings.print_debug_information:
        print()
        print(torch.__config__.show().strip())
        print()
        print(
            f"torch.backends.mkldnn.enabled = [bold]{torch.backends.mkldnn.enabled}[/]"
        )
        print(f"torch.get_num_threads() = [bold]{torch.get_num_threads()}[/]")
        print(
            f"torch.get_num_interop_threads() = [bold]{torch.get_num_interop_threads()}[/]"
        )

    # We don't need gradients as we only do inference.
    torch.set_grad_enabled(False)

    # While determining the optimal batch size, we will try many different batch sizes,
    # resulting in many computation graphs being compiled. Raising the limit (default = 8)
    # avoids errors from TorchDynamo assuming that something is wrong because we
    # recompile too often.
    torch._dynamo.config.cache_size_limit = 64

    # Silence warning spam from Transformers.
    # In my entire career I've never seen a useful warning from that library.
    transformers.logging.set_verbosity_error()

    # Another library that generates warning spam.
    logging.getLogger("lm_eval").setLevel(logging.ERROR)

    # We do our own trial logging, so we don't need the INFO messages
    # about parameters and results.
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # Silence the warning about multivariate TPE being experimental.
    warnings.filterwarnings("ignore", category=ExperimentalWarning)

    study_checkpoint_file = os.path.join(
        settings.study_checkpoint_dir,
        "".join(
            [(c if (c.isalnum() or c in ["_", "-"]) else "--") for c in settings.model]
        )
        + ".jsonl",
    )

    lock_obj = JournalFileOpenLock(study_checkpoint_file)
    existing_study = None

    # Evaluating and reproducing a model don't use the checkpoint, so they don't open it.
    if settings.evaluate_model is None and not reproduction_mode:
        try:
            os.makedirs(settings.study_checkpoint_dir, exist_ok=True)
        except OSError as error:
            print(
                f"[red]Can't create the checkpoint directory [bold]{escape(settings.study_checkpoint_dir)}[/]:[/] {escape(str(error))}"
            )
            raise SystemExit(1) from None

        backend = JournalFileBackend(study_checkpoint_file, lock_obj=lock_obj)
        problem = get_journal_problem(study_checkpoint_file)

        if problem is not None:
            if settings.checkpoint_action != "restart":
                print(
                    f"[red]The checkpoint file [bold]{escape(study_checkpoint_file)}[/] can't be used:[/] {problem} "
                    'To delete the file and start from scratch, set [bold]checkpoint_action[/] to "restart".'
                )
                raise SystemExit(1)

            # Starting from scratch doesn't need the previous run.
            os.truncate(study_checkpoint_file, 0)

        storage = JournalStorage(backend)

        try:
            existing_study = storage.get_all_studies()[0]
        except IndexError:
            pass

    if existing_study is not None:
        choices = []

        if existing_study.user_attrs["finished"]:
            if settings.checkpoint_action is None:
                print()
                print(
                    "[green]You have already processed this model.[/] "
                    "You can show the results from the previous run, allowing you to export models or to run additional trials. "
                    "Alternatively, you can ignore the previous run and start from scratch. "
                    "This will delete the checkpoint file and all results from the previous run."
                )

            choices.append(
                Choice(
                    title="Show the results from the previous run",
                    value="continue",
                )
            )
        else:
            if settings.checkpoint_action is None:
                print()
                print(
                    "[yellow]You have already processed this model, but the run was interrupted.[/] "
                    "You can continue the previous run from where it stopped. This will override any specified settings. "
                    "Alternatively, you can ignore the previous run and start from scratch. "
                    "This will delete the checkpoint file and all results from the previous run."
                )

            choices.append(
                Choice(
                    title="Continue the previous run",
                    value="continue",
                )
            )

        choices.append(
            Choice(
                title="Ignore the previous run and start from scratch",
                value="restart",
            )
        )

        choices.append(
            Choice(
                title="Exit program",
                value="",
            )
        )

        if settings.checkpoint_action is None:
            print()

        action = ask_if_unset(
            settings.checkpoint_action,
            questionary.select(
                "How would you like to proceed?",
                choices=choices,
                style=Style([("highlighted", "reverse")]),
            ),
            "checkpoint_action",
        )

        if action is None or action == "":
            return

        if action == "continue":
            settings = Settings.model_validate_init_only(
                json.loads(existing_study.user_attrs["settings"]), settings
            )
        elif action == "restart":
            os.unlink(study_checkpoint_file)
            backend = JournalFileBackend(study_checkpoint_file, lock_obj=lock_obj)
            storage = JournalStorage(backend)

    # The Hugging Face libraries take every name that is not a directory for a repo ID,
    # so a wrong path would end in tracebacks about the form of repo IDs.
    for field in ("model", "evaluate_model"):
        name = getattr(settings, field)

        if name is None or os.path.isdir(name):
            continue

        try:
            repo_id = is_hf_path(name)
        except HFValidationError:
            raise ConfigurationError(
                f"{field}: '{name}' is neither a directory nor a valid Hugging Face repo ID"
            ) from None

        if not repo_id:
            raise ConfigurationError(f"{field}: '{name}' is not a directory")

    model = Model(settings)
    print()
    print_memory_usage()

    if settings.batch_size == 0:
        print()
        print(
            f"Loading batch size test prompts from [bold]{format_dataset_specification(settings.batch_size_test_prompts)}[/]..."
        )
        batch_size_test_prompts = load_prompts(
            settings,
            settings.batch_size_test_prompts,
        )
        print(f"* [bold]{len(batch_size_test_prompts)}[/] prompts loaded")

        print()
        print("Determining optimal batch size...")

        batch_size = 1
        best_batch_size = -1
        best_performance = -1

        while batch_size <= settings.max_batch_size:
            print(f"* Trying batch size [bold]{batch_size}[/]... ", end="")

            prompts = batch_size_test_prompts * math.ceil(
                batch_size / len(batch_size_test_prompts)
            )
            prompts = prompts[:batch_size]

            try:
                # Warmup run to build the computation graph so that part isn't benchmarked.
                model.get_responses(prompts)

                start_time = time.perf_counter()
                responses = model.get_responses(prompts)
                end_time = time.perf_counter()
            except Exception as error:
                if batch_size == 1:
                    # Even a batch size of 1 already fails.
                    # We cannot recover from this.
                    raise

                formatted = format_exception(error)
                if "\n" in formatted:
                    print(f"[red]Failed:\n{formatted}[/]")
                else:
                    print(f"[red]Failed ({formatted})[/]")

                break

            response_lengths = [
                len(model.tokenizer.encode(response)) for response in responses
            ]
            performance = sum(response_lengths) / (end_time - start_time)

            print(f"[green]Ok[/] ([bold]{performance:.0f}[/] tokens/s)")

            if performance > best_performance:
                best_batch_size = batch_size
                best_performance = performance

            batch_size *= 2

        settings.batch_size = best_batch_size
        print(f"* Chosen batch size: [bold]{settings.batch_size}[/]")

    if settings.response_prefix is None:
        print()
        print(
            f"Loading response prefix test prompts from [bold]{format_dataset_specification(settings.response_prefix_test_prompts)}[/]..."
        )
        response_prefix_test_prompts = load_prompts(
            settings,
            settings.response_prefix_test_prompts,
        )
        print(f"* [bold]{len(response_prefix_test_prompts)}[/] prompts loaded")

        print()
        print(
            "Checking chat template for a closed Chain-of-Thought block or an initializer..."
        )

        # Detect if the model's chat template inserts a closed Chain-of-Thought block
        # (e.g. <think></think>) or an initializer (e.g. <think>) on its own at the end
        # of the user's prompt by using a dummy prompt.
        # If a full closed block is found, no response prefix is required. If only an
        # initializer is found, we use the finalizer as the response prefix (e.g. </think>)
        # so that when it's concatenated, it completes the closed CoT block.
        # LiquidAI's LFM2.5 models and Qwen's Qwen3.5 models do this by
        # inserting the CoT initializer to enable thinking by default.
        #
        # If the model supports system messages, we provide a custom one to
        # override the default system instructions for this case. Because they
        # may contain CoT examples like '[THINK]...[/THINK]', which would trigger
        # false-positive matches when searching in the dummy prompt (e.g. Mistral-3).
        dummy_messages = []
        if model.supports_system_role:
            dummy_messages.append(
                {"role": "system", "content": "You are a helpful assistant."}
            )
        dummy_messages.append({"role": "user", "content": "This is a dummy prompt."})

        # This cast is valid because str is the return type
        # for a single chat operation with tokenize=False.
        dummy_prompt = cast(
            str,
            model.tokenizer.apply_chat_template(
                dummy_messages,
                add_generation_prompt=True,
                tokenize=False,
            ),
        )

        cot_skip_applied = False

        for cot_initializer, cot_finalizer in settings.chain_of_thought_blocks:
            # Check if the chat template already inserts the full closed CoT block
            # (e.g. When thinking is disabled by the chat template).
            # Smaller variants like Qwen/Qwen3.5-2B do this by inserting the full
            # CoT block to disable thinking by default, while larger variants only
            # insert the initializer to enable thinking by default (>=4B).
            # We allow arbitrary characters and whitespaces, including newlines via
            # re.DOTALL between the initializer and the finalizer.
            # This makes the logic more generic for patterns which pre-fill
            # some text (e.g. <think>Some instruction</think>).
            pattern_closed = (
                rf"{re.escape(cot_initializer)}.*{re.escape(cot_finalizer)}"
            )
            if re.search(pattern_closed, dummy_prompt, flags=re.DOTALL):
                settings.response_prefix = ""
                print(
                    f"* Chat template inserts full closed CoT block [bold]{escape(repr(cot_initializer + cot_finalizer))}[/]"
                )
                print("* Response prefix is not required")
                cot_skip_applied = True
                break

            if cot_initializer in dummy_prompt:
                # The chat template already inserted the initializer, so we just
                # supply the finalizer as the response prefix. So that when
                # concatenated to the prompts during generation, it forms a full
                # closed CoT block (e.g. <think></think>).
                # Passing a full closed CoT block for models which only insert the
                # initializer is wrong, resulting in: '<think>\n<think></think>\n\n'
                # during the generation for Qwen3.5 models (>=4B) as an example.
                # Any trailing whitespaces will be handled by the
                # 'Rechecking with prefix' logic below.
                settings.response_prefix = cot_finalizer
                print(
                    f"* Chat template inserts CoT initializer: [bold]{escape(repr(cot_initializer))}[/]"
                )
                print(
                    f"* Remaining CoT finalizer: [bold]{escape(repr(cot_finalizer))}[/]"
                )
                cot_skip_applied = True
                break

        if not cot_skip_applied:
            print("* None found")

        # Fallback to inference for models like mistral-3 which are specifically
        # instructed to generate the CoT block using the system prompt in their
        # chat template, instead of inserting an initializer at the end of
        # the user prompt like the case above. The test prompts do not
        # override the system prompt, so here we expect the model to generate
        # the initializer, which we then close using the finalizer.
        # Some models may inherently generate the CoT block simply due
        # to their training, regardless of instructions.
        if settings.response_prefix is None:
            print()
            print("Checking for common response prefix...")
            responses = model.get_responses_batched(response_prefix_test_prompts)

            # Despite being located in os.path, commonprefix actually performs
            # a naive string operation without any path-specific logic,
            # which is exactly what we need here. Trailing spaces are removed
            # to avoid issues where multiple different tokens that all start
            # with a space character lead to the common prefix ending with
            # a space, which would result in an uncommon tokenization.
            settings.response_prefix = commonprefix(responses).rstrip(" ")

            if settings.response_prefix:
                print(
                    f"* Prefix found: [bold]{escape(repr(settings.response_prefix))}[/]"
                )

                for (
                    cot_initializer,
                    cot_finalizer,
                ) in settings.chain_of_thought_blocks:
                    if settings.response_prefix.startswith(cot_initializer):
                        settings.response_prefix = cot_initializer + cot_finalizer
                        print(
                            f"* Closed Chain-of-Thought block: [bold]{escape(repr(settings.response_prefix))}[/]"
                        )
                        cot_skip_applied = True
                        break
            else:
                print("* None found")

        # Only recheck if we actually supply a prefix to find any missed whitespaces
        # like '</think>' (supplied finalizer) or '[THINK][/THINK]' (supplied closed CoT
        # block for models instructed to think, e.g. mistral-3).
        # When the chat template already inserts a full closed block, response_prefix is ""
        # and rechecking is not required. Otherwise it would just run inference
        # and set common words as the response_prefix (e.g. 'Sure,', 'I cannot').
        if cot_skip_applied and settings.response_prefix:
            # When using a Chain-of-Thought skip, we need to check that the prefix
            # is actually complete (e.g. not missing a trailing newline).
            print("* Rechecking with prefix...")
            responses = model.get_responses_batched(response_prefix_test_prompts)
            additional_prefix = commonprefix(responses).rstrip(" ")
            if additional_prefix:
                settings.response_prefix += additional_prefix
                print(
                    f"* Extended prefix found: [bold]{escape(repr(settings.response_prefix))}[/]"
                )

    evaluator = Evaluator(settings, model)

    if settings.evaluate_model is not None:
        print()
        print(f"Loading model [bold]{settings.evaluate_model}[/]...")
        settings.model = settings.evaluate_model
        model.reset_model()
        print("* Evaluating...")
        for name, score in evaluator.get_scores():
            print(f"  * [bold]{name}:[/] [green]{score.rich_display}[/]")
        return

    if not reproduction_mode and not evaluator.get_objective_names():
        print()
        print(
            "[red]No optimization objectives configured.[/] At least one scorer "
            'must set [bold]optimization[/] to "maximize" or "minimize". '
            "See [bold]config.default.toml[/] for details."
        )
        raise SystemExit(2)

    print()
    print("Loading and initializing modifiers...")
    modifier_entries = load_and_init_modifiers(settings, model)

    # `load_and_init_modifiers` currently guarantees that the returned list has exactly one element.
    # This may change in the future when support for multiple modifiers is implemented.
    modifier_entry = modifier_entries[0]
    modifier = modifier_entry.modifier
    modifier_name = modifier_entry.name

    def write_plugin_settings_to_config() -> None:
        # Plugins may mutate their settings at any time (e.g. pinning dataset
        # commits during initialization, or resolving values during scoring),
        # so the effective plugin settings are recorded immediately before
        # every serialization of the settings object, to ensure that the
        # serialized settings reflect the exact configuration that was used.
        evaluator.write_settings_to_config()
        modifier.write_settings_to_config(
            "modifier",
            modifier_entry.config.instance_name,
        )

    # Clear cache before starting the optimization study.
    # This should free up memory from temporary objects created while initializing modifiers.
    empty_cache()

    start_index = 0
    start_time = time.perf_counter()

    def objective(trial: Trial) -> tuple[float, ...]:
        # A trial that was interrupted is run again, under the same index.
        trial_index = count_complete_trials(trial.study) + 1
        trial.set_user_attr("index", trial_index)

        ctx = Context(settings=settings, model=model)
        parameters = modifier.suggest_parameters(ctx, trial)
        trial.set_user_attr("parameters", parameters.to_dict())

        print()
        print(
            f"[magenta]Running trial [bold]{trial_index}[/] of [bold]{settings.n_trials}[/]...[/]"
        )
        print("* Parameters:")
        for name, value in modifier.render_trial_parameters(trial).items():
            print(f"  * {name} = [bold]{value}[/]")
        print("* Resetting model...")
        modifier.reset_model(ctx)
        print(f"* Modifying model using {modifier_name}...")
        modifier.modify_model(ctx, parameters)
        print("* Evaluating...")
        scores = evaluator.get_scores()
        objective_values = evaluator.get_objective_values(scores)
        for name, score in scores:
            print(f"  * [bold]{name}:[/] [green]{score.rich_display}[/]")

        elapsed_time = time.perf_counter() - start_time
        remaining_time = (elapsed_time / (trial_index - start_index)) * (
            settings.n_trials - trial_index
        )
        print()
        print(f"[grey50]Elapsed time: [bold]{format_duration(elapsed_time)}[/][/]")
        if trial_index < settings.n_trials:
            print(
                f"[grey50]Estimated remaining time: [bold]{format_duration(remaining_time)}[/][/]"
            )
        trial.set_user_attr(
            "scores",
            evaluator.get_paired_score_records(scores),
        )
        print_memory_usage()

        return objective_values

    def objective_wrapper(trial: Trial) -> tuple[float, ...]:
        try:
            return objective(trial)
        except KeyboardInterrupt:
            # Stop the study gracefully on Ctrl+C.
            trial.study.stop()
            raise TrialPruned()

    # Derive objective info from the configured scorers.
    objective_names = evaluator.get_objective_names()
    directions = evaluator.get_objective_directions()

    if not reproduction_mode:
        study = optuna.create_study(
            sampler=TPESampler(
                n_startup_trials=settings.n_startup_trials,
                n_ei_candidates=128,
                multivariate=True,
                seed=settings.seed,
            ),
            storage=storage,
            directions=directions,
            study_name="heretic",
            load_if_exists=True,
        )

        def run_trials(n_trials: int) -> None:
            try:
                study.optimize(objective_wrapper, n_trials=n_trials)
            except KeyboardInterrupt:
                # This additional handler takes care of the small chance that KeyboardInterrupt
                # is raised just between trials, which wouldn't be caught by the handler
                # defined in objective_wrapper above.
                pass

            # Only trials that ran to the end count: an interrupted one is run
            # again when the study is continued.
            if count_complete_trials(study) == settings.n_trials:
                study.set_user_attr("finished", True)

        write_plugin_settings_to_config()
        study.set_user_attr("settings", settings.model_dump_json())
        study.set_user_attr("finished", False)

        start_index = count_complete_trials(study)
        if len(study.trials) > 0:
            print()
            print("Resuming existing study.")

        run_trials(settings.n_trials - start_index)

    trial_loop_active = True

    while trial_loop_active:
        if not reproduction_mode:
            # If no trial has been completed, either the study was stopped by pressing
            # Ctrl+C, which prunes the trial that is running (see objective_wrapper above),
            # or the trials failed: Optuna fails a trial whose objective values it can't
            # accept, such as NaN. The state of the last trial tells which.
            completed_trials = [
                t for t in study.trials if t.state == TrialState.COMPLETE
            ]
            if not completed_trials:
                if [t.state for t in study.trials[-1:]] == [TrialState.FAIL]:
                    raise HereticError(
                        "All trials failed, so there is no trial to choose from. "
                        "Optuna's warnings above give the reason."
                    )

                # Re-raise the interrupt to invoke the standard handler defined below.
                raise KeyboardInterrupt

            # Best trials isn't sorted, so sort by all the scores in non-decreasing order.
            sorted_trials = sorted(
                study.best_trials,
                key=lambda trial: tuple(
                    next(
                        (
                            score["score"]["value"]
                            for score in trial.user_attrs["scores"]
                            if score["name"] == name
                        ),
                        None,
                    )
                    for name in objective_names
                ),
            )

            def format_trial_title(trial: FrozenTrial) -> str:
                prefix = f"[Trial {trial.user_attrs['index']:>3}]"

                # We don't directly use the trial.values here since we need to show the
                # CLI-formatted versions, which are stored in the trial's user attributes.
                score_parts: list[str] = []
                for score in trial.user_attrs["scores"]:
                    name = score["name"]
                    value = Text.from_markup(score["score"]["rich_display"]).plain
                    score_parts.append(f"{name}: {value}")

                return f"{prefix} " + ", ".join(score_parts)

            choices = [
                Choice(title=format_trial_title(trial), value=trial)
                for trial in sorted_trials
            ]

            choices.append(
                Choice(
                    title="Run additional trials",
                    value="continue",
                )
            )

            if settings.enable_shell:
                choices.append(
                    Choice(
                        title="Open in-context Python shell",
                        value="shell",
                    )
                )

            choices.append(
                Choice(
                    title="Exit program",
                    value="",
                )
            )

            print()
            print("[bold green]Optimization finished![/]")

            if settings.trial_index is None:
                print()
                print(
                    "The following trials resulted in Pareto optimal combinations of the optimization objectives. "
                    "After selecting a trial, you will be able to save the model, upload it to Hugging Face, "
                    "chat with it to test how well it works, or run standard benchmarks on it. "
                    "You can return to this menu later to select a different trial. "
                )

        while trial_loop_active:
            # Ensure a predefined trial is only processed once.
            # When reproducing, there is only one trial.
            if settings.trial_index is not None or reproduction_mode:
                trial_loop_active = False

            if reproduction_mode:
                trial = create_trial(
                    values=[],
                    user_attrs={
                        "parameters": reproduction_information["parameters"],
                        "scores": reproduction_information["scores"],
                    },
                )

                # The parameters come from the file, so the modifier
                # might not accept them.
                try:
                    modifier.render_trial_parameters(trial)
                except Exception as error:
                    raise HereticError(
                        f"Invalid reproduction information in {settings.reproduce}: "
                        f"parameters: not accepted by the modifier {modifier_name}: "
                        f"{type(error).__name__}: {error}"
                    ) from error

                print()
                print("Restoring model from reproduction information...")
            else:
                if settings.trial_index is None:
                    print()
                elif settings.trial_index >= len(sorted_trials):
                    raise ConfigurationError(
                        f"trial_index is {settings.trial_index}, but it must be less than "
                        f"{len(sorted_trials)}, the number of Pareto optimal trials."
                    )

                trial = ask_if_unset(
                    None
                    if settings.trial_index is None
                    else sorted_trials[settings.trial_index],
                    questionary.select(
                        "Which trial do you want to use?",
                        choices=choices,
                        style=Style([("highlighted", "reverse")]),
                    ),
                    "trial_index",
                )

                if trial is None or trial == "":
                    return

                if trial == "continue":
                    while True:
                        try:
                            n_additional_trials = ask_if_unset(
                                settings.n_additional_trials,
                                questionary.text(
                                    "How many additional trials do you want to run?"
                                ),
                                "n_additional_trials",
                            )
                            if n_additional_trials is None or n_additional_trials == "":
                                n_additional_trials = 0
                                break
                            n_additional_trials = int(n_additional_trials)
                            if n_additional_trials > 0:
                                break
                            print("[red]Please enter a number greater than 0.[/]")
                        except ValueError:
                            print("[red]Please enter a number.[/]")

                    if n_additional_trials == 0:
                        continue

                    settings.n_trials = (
                        count_complete_trials(study) + n_additional_trials
                    )
                    write_plugin_settings_to_config()
                    study.set_user_attr("settings", settings.model_dump_json())
                    study.set_user_attr("finished", False)

                    run_trials(n_additional_trials)

                    break

                if settings.enable_shell and trial == "shell":
                    print()
                    print(
                        "[bold blue]This is an IPython shell running inside this Heretic session.[/]"
                    )
                    print("Among other things, it has access to the following objects:")
                    print(
                        "* [bold]settings[/], which can be both read from and written to"
                    )
                    print(
                        "* [bold]model[/], with the [bold]model.model[/] and [bold]model.tokenizer[/] Transformers objects"
                    )
                    print(
                        "* [bold]study[/], containing all trials in [bold]study.trials[/], and the Pareto front in [bold]study.best_trials[/]"
                    )
                    print(
                        "* The special function [bold]choose_trial(trial)[/], which exits the shell and proceeds with the normal Heretic flow "
                        "using the given trial object. The trial object is not restricted to trials from the Pareto front, "
                        "and can even be constructed ad-hoc."
                    )
                    print(
                        "[yellow]The shell is not sandboxed and won't stop you from corrupting objects beyond repair. "
                        "With great power comes great responsibility.[/]"
                    )

                    def choose_trial(chosen_trial: Trial) -> None:
                        nonlocal trial
                        trial = chosen_trial
                        IPython.get_ipython().ask_exit()

                    # IPython installs a custom traceback handler
                    # that overrides the Rich handler we installed.
                    old_excepthook = sys.excepthook

                    try:
                        IPython.embed(
                            display_banner=False,
                            colors="neutral",
                            confirm_exit=False,
                        )
                    finally:
                        sys.excepthook = old_excepthook

                    if trial == "shell":
                        # choose_trial wasn't called inside the shell session.
                        continue

                print()
                print(
                    f"Restoring model from trial [bold]{trial.user_attrs['index']}[/]..."
                )

            print("* Parameters:")
            for name, value in modifier.render_trial_parameters(trial).items():
                print(f"  * {name} = [bold]{value}[/]")

            # Read here, where trial is known to be a trial; inside the function
            # below, it could also be None or a string to the type checker.
            trial_parameters = trial.user_attrs["parameters"]

            # Per https://github.com/huggingface/peft/issues/868#issuecomment-1820642893
            # once a LoRA is merged it's expected to be empty. Provide a utility function
            # to restore the previous LoRA-ified state.
            def reset_trial_model():
                ctx = Context(settings=settings, model=model)
                print("* Resetting model...")
                modifier.reset_model(ctx)
                print(f"* Modifying model using {modifier_name}...")
                parameters = modifier.parameters_class.from_dict(trial_parameters)
                modifier.modify_model(ctx, parameters)

            reset_trial_model()

            action_loop_active = True

            while action_loop_active:
                # Ensure a predefined action is only executed once.
                if settings.model_action is not None:
                    action_loop_active = False

                if settings.model_action is None:
                    print()

                action = ask_if_unset(
                    settings.model_action,
                    questionary.select(
                        f"What do you want to do with the {settings.modified_model_type} model?",
                        choices=[
                            Choice(
                                title="Save the model to a local folder",
                                value="save",
                            ),
                            Choice(
                                title="Upload the model to Hugging Face",
                                value="upload",
                            ),
                            Choice(
                                title="Chat with the model",
                                value="chat",
                            ),
                            Choice(
                                title="Benchmark the model",
                                value="benchmark",
                            ),
                            Choice(
                                title="Exit program"
                                if reproduction_mode
                                else "Return to the trial selection menu",
                                value="",
                            ),
                        ],
                        style=Style([("highlighted", "reverse")]),
                    ),
                    "model_action",
                )

                if action is None or action == "":
                    if reproduction_mode:
                        return
                    else:
                        break

                # All actions are wrapped in a try/except block so that if an error occurs,
                # another action can be tried, instead of the program crashing and losing
                # the optimized model.
                try:
                    match action:
                        case "save":
                            save_directory = ask_if_unset(
                                settings.save_directory,
                                questionary.path(
                                    "Path to the folder:",
                                    only_directories=True,
                                ),
                                "save_directory",
                            )
                            if not save_directory:
                                continue

                            strategy = obtain_export_strategy(settings, model)
                            if strategy is None:
                                continue
                            export_adapter, export_merged = _decide_what_to_export(
                                strategy
                            )

                            # If the path is a file, Transformers only logs an error
                            # and doesn't save anything, so we make sure that it fails.
                            os.makedirs(save_directory, exist_ok=True)

                            # Export the adapter before the merged model.
                            # After merging the LoRA weights into the base
                            # model, the separate LoRA weights are deleted
                            # from the memory. If the merged model were exported
                            # first, there would be no adapter left to export.
                            if export_adapter:
                                print("Saving LoRA adapter...")
                                model.model.save_pretrained(
                                    save_directory,
                                    max_shard_size=settings.max_shard_size,
                                )
                            if export_merged:
                                try:
                                    print("Saving merged model...")
                                    merged_model = model.get_merged_model()
                                    merged_model.save_pretrained(
                                        save_directory,
                                        max_shard_size=settings.max_shard_size,
                                    )
                                    del merged_model
                                    empty_cache()
                                    model.tokenizer.save_pretrained(save_directory)
                                    if model.processor is not None:
                                        model.processor.save_pretrained(save_directory)
                                finally:
                                    # Merging deletes the LoRA weights from
                                    # the memory, so we rebuild the trial model
                                    # even when exporting the merged model failed.
                                    # Without this rebuild, there would be no adapter
                                    # left, so the user could not simply retry
                                    # exporting from this menu. Otherwise, it would
                                    # require reselecting a trial again.
                                    reset_trial_model()

                            print(f"Model saved to [bold]{save_directory}[/].")

                            if reproduction_mode:
                                print("Verifying hashes of weight files...")

                                folder = Path(save_directory).resolve()
                                refused = 0

                                for (
                                    filename,
                                    original_sha256,
                                ) in reproduction_information["hashes"].items():
                                    file_path = Path(save_directory) / filename

                                    # The names come from the file, which can come from anywhere,
                                    # so a file outside the folder is never opened. Unlike
                                    # Path.resolve() before Python 3.13, realpath() doesn't
                                    # raise for a link loop.
                                    try:
                                        real_path = Path(os.path.realpath(file_path))
                                        in_folder = real_path.is_relative_to(folder)
                                    except ValueError:
                                        # A null character, which no file name has.
                                        in_folder = False

                                    if Path(filename).is_absolute() or not in_folder:
                                        print(
                                            f"[bold]{escape(filename)}:[/] [red]Refused, because the name is absolute or leads outside the folder[/]"
                                        )
                                        refused += 1
                                    elif file_path.exists():
                                        sha256 = get_file_sha256(file_path)

                                        if sha256.lower() == original_sha256.lower():
                                            print(
                                                f"[bold]{filename}:[/] [green]Hash matches[/]"
                                            )
                                        else:
                                            print(
                                                f"[bold]{filename}:[/] [yellow]Hash doesn't match[/]"
                                            )
                                    else:
                                        print(
                                            f"[bold]{filename}:[/] [red]File not found[/]"
                                        )

                                if refused:
                                    raise HereticError(
                                        f"{refused} of the hashes were not verified, because their "
                                        "names are absolute or lead outside the folder."
                                    )

                        case "upload":
                            # We don't use huggingface_hub.login() because that stores the token on disk,
                            # and since this program will often be run on rented or shared GPU servers,
                            # it's better to not persist credentials.
                            token = huggingface_hub.get_token()
                            if not token:
                                # NOTE: Unlike for most other values obtained from interactive inputs, it is
                                #       not possible to set the token via the settings. This is a security
                                #       precaution to prevent exporting the token under all circumstances.
                                #       For scripting, the correct way to set the token is through the HF_TOKEN
                                #       environment variable, or through the HF token file.
                                token = ask_if_unset(
                                    None,
                                    questionary.password("Hugging Face access token:"),
                                    "HF_TOKEN",
                                )
                            if not token:
                                continue

                            user = huggingface_hub.whoami(token)
                            fullname = user.get(
                                "fullname",
                                user.get("name", "unknown user"),
                            )
                            email = user.get("email", "no email found")
                            print(f"Logged in as [bold]{fullname} ({email})[/]")

                            repo_id = ask_if_unset(
                                settings.upload_repo_id,
                                questionary.text(
                                    "Name of repository:",
                                    default=f"{user['name']}/{Path(settings.model).name}-heretic",
                                ),
                                "upload_repo_id",
                            )
                            if not repo_id:
                                continue

                            visibility = ask_if_unset(
                                None
                                if settings.upload_repo_private is None
                                else (
                                    "Private"
                                    if settings.upload_repo_private
                                    else "Public"
                                ),
                                questionary.select(
                                    "Should the repository be public or private?",
                                    choices=[
                                        "Public",
                                        "Private",
                                    ],
                                    style=Style([("highlighted", "reverse")]),
                                ),
                                "upload_repo_private",
                            )
                            if visibility is None:
                                continue
                            private = visibility == "Private"

                            strategy = obtain_export_strategy(settings, model)
                            if strategy is None:
                                continue

                            # Reproducibility requires that the model and all datasets
                            # are available on the Hugging Face Hub (not local paths),
                            # that all datasets are pinned to a commit (an unpinned
                            # dataset was likely loaded from a local cache), and that
                            # only built-in plugins are used (external plugins cannot
                            # be resolved when reproducing).
                            dataset_specifications: list[DatasetSpecification] = [
                                *evaluator.get_dataset_specifications(),
                                *modifier.get_dataset_specifications(),
                            ]
                            is_reproducible = (
                                is_hf_path(settings.model)
                                and all(
                                    is_dataset_specification_reproducible(specification)
                                    for specification in dataset_specifications
                                )
                                and evaluator.all_scorers_reproducible()
                                and evaluator.all_scorers_builtin()
                                and modifier.reproducible
                                and is_builtin_plugin(modifier_entry.config.plugin)
                                and not reproduction_mode
                            )

                            if is_reproducible:
                                if settings.upload_reproducibility_information is None:
                                    print(
                                        "Heretic can add information to the repository that allows others to reproduce the model. "
                                        "This is optional, but valuable to the community as both a learning tool and to preserve computational work already done. "
                                        "Guaranteeing reproducibility requires basic system information (Python and OS version, CPU and GPU/accelerator info) "
                                        "as tensor operations can give different results in different system environments. "
                                        "[bold]The information does not include any file system paths or other private data.[/]"
                                    )

                                reproducibility_information = ask_if_unset(
                                    settings.upload_reproducibility_information,
                                    questionary.select(
                                        "Which reproducibility information do you want to add?",
                                        choices=[
                                            Choice(
                                                title="Full: Settings, package versions, and system information",
                                                value="full",
                                            ),
                                            Choice(
                                                title="Basic: Settings and package versions",
                                                value="basic",
                                            ),
                                            Choice(
                                                title="Don't add any reproducibility information",
                                                value="none",
                                            ),
                                        ],
                                        style=Style([("highlighted", "reverse")]),
                                    ),
                                    "upload_reproducibility_information",
                                )
                                if reproducibility_information is None:
                                    continue
                            else:
                                reproducibility_information = "none"

                            export_adapter, export_merged = _decide_what_to_export(
                                strategy
                            )

                            # Export the adapter before the merged model.
                            # After merging the LoRA weights into the base
                            # model, the separate LoRA weights are deleted
                            # from the memory. If the merged model were exported
                            # first, there would be no adapter left to export.
                            # Both models are typed as the PushToHubMixin that defines
                            # push_to_hub: PreTrainedModel wraps it with functools.wraps,
                            # which hides from the type checker that it is a method.
                            if export_adapter:
                                print("Uploading LoRA adapter...")
                                adapter: PushToHubMixin = model.model
                                adapter.push_to_hub(
                                    repo_id,
                                    private=private,
                                    max_shard_size=settings.max_shard_size,
                                    token=token,
                                )
                            if export_merged:
                                try:
                                    print("Uploading merged model...")
                                    merged_model: PushToHubMixin = (
                                        model.get_merged_model()
                                    )
                                    merged_model.push_to_hub(
                                        repo_id,
                                        private=private,
                                        max_shard_size=settings.max_shard_size,
                                        token=token,
                                    )
                                    del merged_model
                                    empty_cache()
                                    model.tokenizer.push_to_hub(
                                        repo_id,
                                        private=private,
                                        token=token,
                                    )
                                    if model.processor is not None:
                                        model.processor.push_to_hub(
                                            repo_id,
                                            private=private,
                                            token=token,
                                        )
                                finally:
                                    # Merging deletes the LoRA weights from
                                    # the memory, so we rebuild the trial model
                                    # even when exporting the merged model failed.
                                    # Without this rebuild, there would be no adapter
                                    # left, so the user could not simply retry
                                    # exporting from this menu. Otherwise, it would
                                    # require reselecting a trial again.
                                    reset_trial_model()

                            if is_hf_path(settings.model):
                                card = ModelCard.load(settings.model)
                            else:
                                card_path = (
                                    Path(settings.model)
                                    / huggingface_hub.constants.REPOCARD_NAME
                                )
                                if card_path.exists():
                                    card = ModelCard.load(card_path)
                                else:
                                    card = None

                            if card is not None:
                                if card.data is None:
                                    card.data = ModelCardData()
                                if card.data.tags is None:
                                    card.data.tags = []
                                if "heretic" not in card.data.tags:
                                    card.data.tags.append("heretic")
                                for tag in settings.upload_tags:
                                    if tag not in card.data.tags:
                                        card.data.tags.append(tag)
                                if (
                                    reproducibility_information != "none"
                                    and "reproducible" not in card.data.tags
                                ):
                                    card.data.tags.append("reproducible")

                                # Must be a Hugging Face Hub repository ID,
                                # so local paths are excluded.
                                if is_hf_path(settings.model):
                                    card.data.base_model = settings.model

                                # If the user opted in to share the reproducibility information,
                                # then we add the datasets that were used, in the `datasets` field
                                # of the model card. If the reproducibility information is not
                                # shared, no datasets are added, regardless of the upload method.
                                if reproducibility_information != "none":
                                    # Reproducibility checks for the datasets already validate HF path,
                                    # public availability, and commit pinning when reproducibility
                                    # information is shared. So `is_hf_path` would be redundant here.
                                    datasets: list[str] = list(
                                        dict.fromkeys(
                                            single_dataset.dataset
                                            for specification in dataset_specifications
                                            for single_dataset in iter_single_datasets(
                                                specification,
                                            )
                                        )
                                    )
                                    if datasets:
                                        card.data.datasets = datasets

                                card.text = (
                                    get_readme_intro(
                                        settings,
                                        modifier,
                                        trial,
                                        reproducibility_information != "none",
                                    )
                                    + card.text
                                )
                                card.push_to_hub(repo_id, token=token)

                            if reproducibility_information != "none":
                                # Record the final effective plugin settings so that the
                                # exported config.toml and reproduce.json reflect the exact
                                # configuration that was used.
                                write_plugin_settings_to_config()
                                # Refresh the settings stored in the study journal to allow
                                # continuation with the current plugin state.
                                study.set_user_attr(
                                    "settings",
                                    settings.model_dump_json(),
                                )

                                # Set the number of trials to the number of actual completed trials
                                # for the reproduction configuration.
                                # These updates are deliberately *not* written to the journal,
                                # because the purpose of the journal is continuing the study with
                                # more trials, and potentially choosing a different export strategy.
                                settings.n_trials = len(study.trials)
                                current_export_strategy = settings.export_strategy
                                settings.export_strategy = strategy

                                try:
                                    upload_reproduce_folder(
                                        repo_id,
                                        settings,
                                        dataset_specifications,
                                        token,
                                        checkpoint_path=study_checkpoint_file,
                                        trial=trial,
                                        include_system_information=(
                                            reproducibility_information == "full"
                                        ),
                                    )
                                finally:
                                    settings.export_strategy = current_export_strategy

                            print(f"Model uploaded to [bold]{repo_id}[/].")

                            if reproduction_mode:
                                print("Verifying hashes of weight files...")

                                api = HfApi()
                                model_info = api.model_info(
                                    repo_id,
                                    files_metadata=True,
                                    token=token,
                                )

                                if not model_info.siblings:
                                    raise RuntimeError(
                                        "Could not fetch uploaded model hashes."
                                    )

                                for (
                                    filename,
                                    original_sha256,
                                ) in reproduction_information["hashes"].items():
                                    file_found = False

                                    for file in model_info.siblings:
                                        if file.rfilename == filename:
                                            sha256 = getattr(file, "lfs", {}).get(
                                                "sha256"
                                            )
                                            if not sha256:
                                                raise RuntimeError(
                                                    "Could not fetch uploaded model hashes."
                                                )

                                            if (
                                                sha256.lower()
                                                == original_sha256.lower()
                                            ):
                                                print(
                                                    f"[bold]{filename}:[/] [green]Hash matches[/]"
                                                )
                                            else:
                                                print(
                                                    f"[bold]{filename}:[/] [yellow]Hash doesn't match[/]"
                                                )

                                            file_found = True
                                            break

                                    if not file_found:
                                        print(
                                            f"[bold]{filename}:[/] [red]File not found[/]"
                                        )

                        case "chat":
                            print()
                            print(
                                "[cyan]Press Ctrl+C at any time to return to the menu.[/]"
                            )

                            chat = [
                                {"role": "system", "content": settings.system_prompt},
                            ]

                            while True:
                                try:
                                    message = questionary.text(
                                        "User:",
                                        qmark=">",
                                    ).unsafe_ask()
                                    if not message:
                                        break
                                    chat.append({"role": "user", "content": message})

                                    print("[bold]Assistant:[/] ", end="")
                                    response = model.stream_chat_response(chat)
                                    chat.append(
                                        {"role": "assistant", "content": response}
                                    )
                                except (KeyboardInterrupt, EOFError):
                                    # Ctrl+C/Ctrl+D
                                    break

                        case "benchmark":
                            benchmarks = ask_if_unset(
                                None,
                                questionary.checkbox(
                                    "Which benchmarks do you want to run?",
                                    [
                                        Choice(
                                            title=f"{benchmark.name}: {benchmark.description}",
                                            value=benchmark,
                                        )
                                        for benchmark in settings.benchmarks
                                    ],
                                    style=Style([("highlighted", "reverse")]),
                                ),
                                None,
                            )
                            if not benchmarks:
                                continue

                            scope = ask_if_unset(
                                None,
                                questionary.select(
                                    (
                                        f"Do you want to benchmark the original model along with the {settings.modified_model_type} model? "
                                        "Benchmarking both models allows you to compare the scores, but it takes twice as much time."
                                    ),
                                    choices=[
                                        f"Benchmark only the {settings.modified_model_type} model",
                                        "Benchmark both models",
                                    ],
                                    style=Style([("highlighted", "reverse")]),
                                ),
                                None,
                            )
                            if scope is None:
                                continue
                            benchmark_original_model = scope == "Benchmark both models"

                            tokenizer = model.tokenizer
                            # HFLM takes only these two kinds of tokenizer, and asserts it.
                            assert isinstance(
                                tokenizer,
                                (PreTrainedTokenizer, PreTrainedTokenizerFast),
                            )

                            hflm = HFLM(
                                pretrained=model.model,
                                tokenizer=tokenizer,
                                batch_size="auto",
                            )

                            table = Table()
                            table.add_column("Benchmark")
                            table.add_column("Metric")
                            if benchmark_original_model:
                                table.add_column("This model", justify="right")
                                table.add_column("Original model", justify="right")
                            else:
                                table.add_column("Value", justify="right")

                            def format_value(value: Any) -> str:
                                if isinstance(
                                    value,
                                    (float, np.floating),
                                ):
                                    return f"{value:.4f}"
                                else:
                                    return f"{value}"

                            try:
                                first_benchmark = True

                                for benchmark in benchmarks:
                                    print(
                                        f"Running benchmark [bold]{benchmark.name}[/]..."
                                    )

                                    def get_results() -> dict[str, Any]:
                                        results = lm_eval.simple_evaluate(
                                            model=hflm,
                                            tasks=[benchmark.task],
                                        )
                                        return results["results"][benchmark.task]

                                    results = get_results()
                                    if benchmark_original_model:
                                        # Only the PEFT model has an adapter to switch off.
                                        assert isinstance(model.model, PeftModel)
                                        with model.model.disable_adapter():
                                            original_results = get_results()

                                    first_row = True

                                    for metric, value in results.items():
                                        # Skip non-metrics.
                                        if metric in ["name", "alias", "sample_len"]:
                                            continue

                                        if first_row and not first_benchmark:
                                            if benchmark_original_model:
                                                table.add_row("", "", "", "")
                                            else:
                                                table.add_row("", "", "")

                                        cells = [
                                            benchmark.name if first_row else "",
                                            metric,
                                            format_value(value),
                                        ]
                                        if benchmark_original_model:
                                            cells.append(
                                                format_value(original_results[metric])
                                            )
                                        table.add_row(*cells)

                                        first_row = False
                                        first_benchmark = False
                            except KeyboardInterrupt:
                                pass

                            # The benchmark run might have been cancelled by the user
                            # before any benchmark was completed, so we only print results
                            # if there actually are some.
                            if table.rows:
                                print(table)

                except Exception as error:
                    formatted = format_exception(error)
                    if "\n" in formatted:
                        print(f"[red]Error:\n{formatted}[/]")
                    else:
                        print(f"[red]Error: {formatted}[/]")

                    # With a predefined trial and action, the program ends here without
                    # asking what to do next, so it must report the failure itself.
                    if (
                        # When reproducing, there is only one trial.
                        (settings.trial_index is not None or reproduction_mode)
                        and settings.model_action is not None
                    ):
                        raise SystemExit(1)


def main(settings: Settings | None = None):
    rich.traceback.install()

    try:
        run(load_settings() if settings is None else settings)
    except HereticError as error:
        exit_with_error(error)
    except BaseException as error:
        # Transformers appears to handle KeyboardInterrupt (or BaseException)
        # internally in some places, which can re-raise a different error in the handler,
        # masking the root cause. We therefore check both the error itself and its context.
        if isinstance(error, KeyboardInterrupt) or isinstance(
            error.__context__, KeyboardInterrupt
        ):
            print()
            print("[red]Shutting down...[/]")
        else:
            raise
