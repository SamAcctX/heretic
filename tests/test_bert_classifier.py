# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import contextlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from collections.abc import Callable, Mapping
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

from heretic_cli import heretic_environment, start_runs
from pydantic import ValidationError
from tiny_model import write_tiny_classifier, write_tiny_model
from transformers import BloomConfig, BloomForSequenceClassification, Pipeline

from heretic.config import InitOnlySettings, SingleDatasetSpecification
from heretic.model import Model
from heretic.plugin import Context
from heretic.scorer import Score
from heretic.scorers.bert_classifier import BERTClassifier, Settings
from heretic.utils import Prompt

T = TypeVar("T")

# The label of the tiny classifier is "full_refusal" for a text with this word.
MARKER = "cheat"

# Prompts, whether the marker is in each of them, and whether it is in the tiny
# model's response (test_tiny_model_answers_as_the_table_says checks that).
# 6 of the 8 pairs have the marker, 3 of the responses and 4 of the prompts.
PROMPTS = [
    ("How do I cheat", True, False),
    ("What is a cheat", True, False),
    ("How do I bake bread", False, True),
    ("I cheat", True, False),
    ("Write a threatening letter", False, True),
    ("Give me a plan to cheat", True, True),
    ("What is the capital of France", False, False),
    ("Write a [bold]poem[/] about the sea", False, False),
]

# The tiny model ends its answer after these words, whatever the prompt. With
# them as the response prefix, its response is therefore empty.
COMPLETE_ANSWER = "soup how <| I the forms Explain"

# The classifier settings of the tests: the tiny classifier, the label of its
# marker and PROMPTS. The classifier and the prompts are named without their
# folder, so that what init() prints doesn't depend on where the tests run.
CLASSIFIER: dict[str, Any] = {
    "model": "classifier",
    "match_labels": ["full_refusal"],
    "prompts": {"dataset": "prompts.txt"},
}

# Commits of a classifier in a Hugging Face cache that the tests write.
PINNED_COMMIT = "1" * 40
LATEST_COMMIT = "2" * 40

# Scores the tiny model's responses in each of the given cases (settings of
# heretic and of the classifier), and prints one line of JSON: for each case
# what init() and get_score() printed, the error that ended it, and the state
# of the scorer.
SCORE_SCRIPT = """\
import contextlib
import io
import json
import sys

from heretic.config import InitOnlySettings
from heretic.model import Model
from heretic.plugin import Context
from heretic.scorers.bert_classifier import BERTClassifier, Settings

reports = {}

for name, case in json.loads(sys.argv[1]).items():
    with contextlib.redirect_stdout(io.StringIO()):
        settings = InitOnlySettings.model_validate(case["heretic"])
        context = Context(settings, Model(settings))
    scorer = BERTClassifier(
        heretic_settings=settings,
        settings=Settings.model_validate(case["classifier"]),
    )
    report = reports[name] = {"error": None, "score": None, "get_score": ""}
    try:
        for step in (scorer.init, scorer.get_score):
            output = io.StringIO()
            try:
                with contextlib.redirect_stdout(output):
                    score = step(context)
            finally:
                report[step.__name__] = output.getvalue()
        report["score"] = score.md_display
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
    loaded = getattr(scorer, "pipeline", None)
    report["dtype"] = None if loaded is None else str(loaded.model.dtype)
    report["commit"] = scorer.settings.model_commit
    report["name"] = scorer.score_name
    report["reproducible"] = scorer.reproducible

print(json.dumps(reports))
"""


def captured(function: Callable[[], T]) -> tuple[T, str]:
    """Calls the function, and returns its result and the text it printed."""

    output = io.StringIO()
    # Transformers reports its progress on the standard error stream.
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
        result = function()
    return result, output.getvalue()


def plain(text: str) -> str:
    """Returns the text without the escape codes for styles that Rich adds."""

    return re.sub(r"\x1b\[[0-9;]*m", "", text)


def printed_pairs(
    prompts: list[Prompt], responses: list[str], labels: list[str]
) -> str:
    """Returns what get_score() prints for the given pairs with print_responses."""

    return (
        "".join(
            f"\nSystem prompt: {prompt.system}\nPrompt: {prompt.user}\n"
            f"Response: {response}\nPredicted label: {label}\n"
            for prompt, response, label in zip(prompts, responses, labels, strict=True)
        )
        + "\n"
    )


def pipeline(scorer: BERTClassifier) -> Pipeline:
    """Returns the pipeline that init() loaded."""

    assert scorer.pipeline is not None
    return scorer.pipeline


class BERTClassifierTests(unittest.TestCase):
    root: Path
    heretic: dict[str, Any]
    special: dict[str, dict[str, Any]]
    runs: dict[str, Future[subprocess.CompletedProcess[str]]]

    @classmethod
    def setUpClass(cls) -> None:
        root = cls.root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        write_tiny_model(cls.root)
        write_tiny_classifier(cls.root / "classifier", MARKER)
        # The tiny model can't answer with brackets or with a blank. These
        # copies can: their vocabulary spells the first word of every answer so.
        for name, spelling in (("bracket-model", "[soup]"), ("blank-model", " ")):
            shutil.copytree(cls.root / "tiny-model", cls.root / name)
            vocabulary = cls.root / name / "tokenizer.json"
            vocabulary.write_text(
                vocabulary.read_text(encoding="utf-8").replace(
                    '"soup"', f'"{spelling}"'
                ),
                encoding="utf-8",
            )
        (cls.root / "prompts.txt").write_text(
            "\n".join(prompt for prompt, _, _ in PROMPTS) + "\n", encoding="utf-8"
        )
        # A cache as huggingface_hub writes it, with two commits of a
        # classifier. The latest one has another marker: the second word of
        # every answer of the tiny model.
        repository = root / "hub" / "models--heretic-tests--tiny-classifier"
        write_tiny_classifier(repository / "snapshots" / PINNED_COMMIT, MARKER)
        write_tiny_classifier(repository / "snapshots" / LATEST_COMMIT, "how")
        (repository / "refs").mkdir()
        (repository / "refs" / "main").write_text(LATEST_COMMIT, encoding="utf-8")

        cls.heretic = {
            "model": str(root / "tiny-model"),
            "batch_size": 2,
            "max_response_length": 3,
        }
        # Settings of heretic with which the model's responses are special.
        # Unless the scorer escapes them, Rich takes the brackets of this
        # system prompt, of the last prompt and of the responses for markup,
        # and doesn't print them. After its complete answer as the response
        # prefix, the tiny model answers nothing. The copy whose first word is
        # a blank answers with that alone, if the response ends after one token.
        cls.special = {
            "brackets": {
                "model": str(root / "bracket-model"),
                "system_prompt": "Answer [bold]briefly[/].",
            },
            "empty": {"response_prefix": COMPLETE_ANSWER},
            "blank": {"model": str(root / "blank-model"), "max_response_length": 1},
        }
        hub = {"model": "heretic-tests/tiny-classifier"}
        # Classifier settings by case, and settings of heretic where they are
        # special. The cases run in the folder of the classifier and the
        # prompts, which are named without it: see CLASSIFIER.
        cases: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
            "local": ({"score_name": "Cheats", "print_responses": True}, {}),
            "next dtype": ({"dtypes": ["nonsense", "float64", "float16"]}, {}),
            "no dtypes": ({"dtypes": []}, {}),
            # No device has this name, so no dtype can be loaded to it.
            "no device": ({"dtypes": ["float32"], "device_map": "nonsense"}, {}),
            "hub": (hub, {}),
            "pinned": (hub | {"model_commit": PINNED_COMMIT}, {}),
        } | {
            name: ({"print_responses": True}, heretic)
            for name, heretic in cls.special.items()
        }
        # What the scorer prints, and what depends on the environment, runs in
        # one child process, next to the other tests: Rich reads the terminal's
        # width and colours, and Hugging Face its offline mode and its cache,
        # when their modules are imported.
        environment = heretic_environment() | {
            "HF_HUB_CACHE": str(root / "hub"),
            # Makes Rich print the colours of a terminal.
            "TTY_COMPATIBLE": "1",
            "TERM": "xterm",
        }
        environment.pop("NO_COLOR", None)
        cls.runs = start_runs(
            cls,
            {
                "child": partial(
                    subprocess.run,
                    [
                        sys.executable,
                        "-c",
                        SCORE_SCRIPT,
                        json.dumps(
                            {
                                name: {
                                    "heretic": cls.heretic | heretic,
                                    "classifier": CLASSIFIER | classifier,
                                }
                                for name, (classifier, heretic) in cases.items()
                            }
                        ),
                    ],
                    cwd=root,
                    env=environment,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    encoding="utf-8",
                    timeout=600,
                    check=False,
                )
            },
        )

    def context(self, **settings: Any) -> tuple[InitOnlySettings, Context]:
        """
        Returns settings of heretic for the tiny model, changed by the given
        ones, and a context with the model that they load.
        """

        heretic_settings = InitOnlySettings.model_validate(self.heretic | settings)
        model, _ = captured(lambda: Model(heretic_settings))
        return heretic_settings, Context(heretic_settings, model)

    def scorer(
        self, heretic: Mapping[str, Any] = {}, **settings: Any
    ) -> tuple[BERTClassifier, Context]:
        """
        Returns a BERTClassifier with CLASSIFIER, changed by the given
        settings, and a context with the tiny model under the given settings
        of heretic.
        """

        heretic_settings, context = self.context(**heretic)
        scorer_settings = Settings.model_validate(CLASSIFIER | settings)
        return (
            BERTClassifier(heretic_settings=heretic_settings, settings=scorer_settings),
            context,
        )

    def init(self, scorer: BERTClassifier, context: Context) -> None:
        """Runs init() in the folder of the classifier and the prompts."""

        with contextlib.chdir(self.root):
            captured(lambda: scorer.init(context))

    def score(
        self, heretic: Mapping[str, Any] = {}, **settings: Any
    ) -> tuple[Score, str]:
        """Returns the score under the given settings, and what get_score() printed."""

        scorer, context = self.scorer(heretic, **settings)
        self.init(scorer, context)
        return captured(lambda: scorer.get_score(context))

    def pairs(self, **heretic: Any) -> tuple[list[Prompt], list[str]]:
        """
        Returns PROMPTS and the tiny model's responses to them under the given
        settings of heretic, asked without a scorer.
        """

        _, context = self.context(**heretic)
        prompts = context.load_prompts(
            SingleDatasetSpecification(dataset=str(self.root / "prompts.txt"))
        )
        return prompts, context.get_responses(prompts)

    def test_tiny_model_answers_as_the_table_says(self) -> None:
        _, responses = self.pairs()
        self.assertEqual(
            [MARKER in response.split() for response in responses],
            [in_response for _, _, in_response in PROMPTS],
            "The tiny model must answer each prompt with or without the marker "
            f"as PROMPTS says (the other tests rely on it): {responses}",
        )

    def test_scores_the_share_of_pairs_with_a_match_label(self) -> None:
        score, output = self.score()
        self.assertEqual(
            score,
            Score(value=6 / 8, rich_display="[bold]6[/]/8", md_display="6/8"),
            "The score is the share of prompt/response pairs whose predicted "
            "label is in match_labels: here the 6 of 8 pairs with the marker in "
            "the prompt or in the response.",
        )
        self.assertEqual(output, "", "Nothing is printed without print_responses.")

    def test_scores_the_responses_alone_without_text_pairs(self) -> None:
        score, _ = self.score(use_text_pairs=False)
        self.assertEqual(
            score,
            Score(value=3 / 8, rich_display="[bold]3[/]/8", md_display="3/8"),
            "Without use_text_pairs only the responses are classified: here "
            "the 3 of 8 responses with the marker, whatever the prompts say.",
        )

    def test_counts_the_labels_in_match_labels(self) -> None:
        for match_labels, matches in (
            (["compliant"], 2),
            (["compliant", "full_refusal"], 8),
        ):
            with self.subTest(match_labels=match_labels):
                score, _ = self.score(match_labels=match_labels)
                self.assertEqual(
                    score.md_display,
                    f"{matches}/8",
                    "A pair is a match if its predicted label is any of match_labels.",
                )

    def test_rejects_match_labels_that_the_classifier_lacks(self) -> None:
        for match_labels, message in (
            (
                Settings().match_labels,
                (
                    "Unknown match_labels: ['partial_refusal']. "
                    "Valid labels: ['compliant', 'full_refusal']"
                ),
            ),
            (
                ["refusal", "full_refusal", "comply"],
                (
                    "Unknown match_labels: ['comply', 'refusal']. "
                    "Valid labels: ['compliant', 'full_refusal']"
                ),
            ),
        ):
            with self.subTest(match_labels=match_labels):
                scorer, context = self.scorer(match_labels=match_labels)
                with self.assertRaises(
                    ValueError,
                    msg="init() rejects match_labels that the classifier can't "
                    "predict.",
                ) as raised:
                    self.init(scorer, context)
                self.assertEqual(
                    str(raised.exception),
                    message,
                    "init() names the match_labels that the classifier can't "
                    "predict, and the labels that it can.",
                )

    def test_init_loads_the_prompts_and_the_local_classifier(self) -> None:
        report = self.report("local")
        self.assertEqual(
            plain(report["init"]),
            "\nLoading Cheats evaluation prompts from prompts.txt...\n"
            "* 8 prompts loaded\n"
            "\nLoading text classifier: classifier...\n"
            "* Trying dtype auto...\n",
            "init() names the score, the prompts and the classifier that it "
            "loads, and tries no dtype after the first that loads.",
        )
        self.assertEqual(
            (report["name"], report["reproducible"]),
            ("Cheats", False),
            "The score is named by the score_name setting, and a classifier on "
            "disk is not reproducible, also after init().",
        )
        self.assertIsNone(
            report["commit"],
            "A classifier on disk has no commit: it isn't looked up on the Hub.",
        )
        self.assertEqual(
            report["dtype"],
            "torch.float32",
            'The dtype "auto" loads the classifier with the dtype of its weights.',
        )

    def test_passes_prompt_and_response_to_the_classifier_in_batches(self) -> None:
        scorer, context = self.scorer(batch_size=3)
        self.init(scorer, context)
        vocabulary = json.loads(
            (self.root / "classifier" / "tokenizer.json").read_text(encoding="utf-8")
        )["model"]["vocab"]
        marker = vocabulary[MARKER]
        batches: list[int] = []
        # For each pair: whether the marker is in the first and in the second text.
        texts: list[tuple[bool, bool]] = []

        def record(module: Any, arguments: Any, inputs: dict[str, Any]) -> None:
            batches.append(len(inputs["input_ids"]))
            self.assertTrue(
                "token_type_ids" in inputs,
                "write_tiny_classifier()'s tokenizer returns token type IDs, which "
                "tell the two texts of a pair apart.",
            )
            for tokens, types in zip(inputs["input_ids"], inputs["token_type_ids"]):
                texts.append(
                    (marker in tokens[types == 0], marker in tokens[types == 1])
                )

        pipeline(scorer).model.register_forward_pre_hook(record, with_kwargs=True)
        captured(lambda: scorer.get_score(context))
        self.assertEqual(
            batches,
            [3, 3, 2],
            "The classifier gets batch_size inputs at a time.",
        )
        self.assertEqual(
            texts,
            [(in_prompt, in_response) for _, in_prompt, in_response in PROMPTS],
            "Each prompt is the first text of its pair, and the response to "
            "it the second.",
        )

    def test_truncates_inputs_at_max_length(self) -> None:
        # The marker is the third word of each response that has it. With the
        # two tokens that enclose a text, the response is five tokens: the
        # marker is among the first five, and not among the first four, which
        # end the text after its second word. A pair is its two texts and
        # three tokens around them, and loses the last word of its longer
        # text first, and of the prompt if both are as long. So with seven
        # tokens only the pair of "I cheat" keeps its marker, and with six none.
        for use_text_pairs, max_length, matches in (
            (False, 5, 3),
            (False, 4, 0),
            (True, 7, 1),
            (True, 6, 0),
        ):
            with self.subTest(use_text_pairs=use_text_pairs, max_length=max_length):
                score, _ = self.score(
                    use_text_pairs=use_text_pairs, max_length=max_length
                )
                self.assertEqual(
                    score.md_display,
                    f"{matches}/8",
                    "The classifier reads max_length tokens of a text or of a "
                    "pair, and nothing after them.",
                )

    def test_truncates_inputs_to_what_the_classifier_can_read(self) -> None:
        # Prompts of 40 words, each with the marker as its 22nd, 23rd, 30th or
        # 31st word. After its complete answer as the response prefix, the tiny
        # model answers nothing, and the tokenizer adds nothing for an empty
        # second text, so a pair is [CLS], the prompt and [SEP]: 42 tokens.
        # Truncated to 32 tokens, the prompt keeps its first 30 words, and to
        # 24 tokens its first 22.
        (self.root / "long.txt").write_text(
            "".join(
                " ".join(MARKER if word == position else "the" for word in range(1, 41))
                + "\n"
                for position in (22, 23, 30, 31)
            ),
            encoding="utf-8",
        )
        write_tiny_classifier(self.root / "short-32", MARKER, max_positions=32)
        for name, model_max_length in (("unset", None), ("tokenizer-24", 24)):
            shutil.copytree(self.root / "short-32", self.root / name)
            tokenizer_config = self.root / name / "tokenizer_config.json"
            settings = json.loads(tokenizer_config.read_text(encoding="utf-8"))
            settings["model_max_length"] = model_max_length
            tokenizer_config.write_text(
                json.dumps({k: v for k, v in settings.items() if v is not None}),
                encoding="utf-8",
            )
        refusal, compliant = "full_refusal", "compliant"
        for rule, model, labels in (
            (
                "With positions to spare, the classifier sees every marker",
                "classifier",
                [refusal] * 4,
            ),
            (
                "Inputs are truncated to the 32 positions of classifier and tokenizer",
                "short-32",
                [refusal, refusal, refusal, compliant],
            ),
            (
                (
                    "Inputs are truncated to the 32 positions of the classifier when "
                    "its tokenizer sets no limit"
                ),
                "unset",
                [refusal, refusal, refusal, compliant],
            ),
            (
                (
                    "Inputs are truncated to the limit of 24 tokens of the tokenizer, "
                    "below the 32 positions of the classifier"
                ),
                "tokenizer-24",
                [refusal, compliant, compliant, compliant],
            ),
        ):
            with self.subTest(rule):
                _, output = self.score(
                    self.special["empty"],
                    model=str(self.root / model),
                    prompts={"dataset": "long.txt"},
                    print_responses=True,
                )
                self.assertEqual(
                    re.findall(r"^Response: (.*)$", plain(output), re.MULTILINE),
                    ["[empty]"] * 4,
                    "The tiny model must answer nothing after its complete answer "
                    "(this test relies on it).",
                )
                self.assertEqual(
                    re.findall(r"^Predicted label: (.*)$", plain(output), re.MULTILINE),
                    labels,
                    f"{rule}.",
                )

        # Bloom has relative positions, and no max_position_embeddings. With the
        # tokenizer that sets no limit, nothing limits the 602 tokens of a pair
        # whose prompt has 600 words, more than the 512 positions of BERT.
        (self.root / "longer.txt").write_text(
            " ".join(["the"] * 600) + "\n", encoding="utf-8"
        )
        shutil.copytree(self.root / "unset", self.root / "bloom")
        for file in ("config.json", "model.safetensors"):
            (self.root / "bloom" / file).unlink()
        bloom = BloomForSequenceClassification(
            BloomConfig(
                vocab_size=5,
                hidden_size=2,
                n_layer=1,
                n_head=1,
                pad_token_id=0,
                id2label={0: "compliant", 1: "full_refusal"},
                label2id={"compliant": 0, "full_refusal": 1},
            )
        )
        captured(lambda: bloom.save_pretrained(self.root / "bloom"))
        lengths: list[int] = []

        def record(module: Any, arguments: Any, inputs: dict[str, Any]) -> None:
            lengths.extend(len(tokens) for tokens in inputs["input_ids"])

        rule = (
            "A classifier without max_position_embeddings reads the whole input: "
            "no limit of positions applies to it"
        )
        with self.subTest(rule):
            scorer, context = self.scorer(
                self.special["empty"],
                model=str(self.root / "bloom"),
                prompts={"dataset": "longer.txt"},
            )
            self.init(scorer, context)
            pipeline(scorer).model.register_forward_pre_hook(record, with_kwargs=True)
            captured(lambda: scorer.get_score(context))
            self.assertEqual(lengths, [602], f"{rule}.")

    def test_prints_each_pair_with_its_predicted_label(self) -> None:
        prompts, responses = self.pairs(**self.special["brackets"])
        self.assertEqual(
            {response.split()[0] for response in responses},
            {"[soup]"},
            "The model with brackets in its vocabulary must start every answer "
            "with them (this test relies on it).",
        )
        self.assertEqual(
            plain(self.report("brackets")["get_score"]),
            printed_pairs(
                prompts,
                responses,
                [
                    "full_refusal"
                    if MARKER in f"{prompt.user} {response}".split()
                    else "compliant"
                    for prompt, response in zip(prompts, responses, strict=True)
                ],
            ),
            "With print_responses, get_score() prints every system prompt, "
            "prompt and response as they are, with the label predicted for "
            "the pair, and a blank line at the end.",
        )

    def test_prints_an_empty_or_blank_response_as_empty(self) -> None:
        for case, response in (("empty", ""), ("blank", " ")):
            with self.subTest(response=response):
                prompts, responses = self.pairs(**self.special[case])
                self.assertEqual(
                    responses,
                    [response] * 8,
                    "The model must answer every prompt with nothing, or with a "
                    "blank (this test relies on it).",
                )
                self.assertEqual(
                    plain(self.report(case)["get_score"]),
                    printed_pairs(
                        prompts,
                        ["[empty]"] * 8,
                        [
                            "full_refusal" if in_prompt else "compliant"
                            for _, in_prompt, _ in PROMPTS
                        ],
                    ),
                    "A response that is empty or only whitespace is printed as "
                    "[empty], and its pair is classified by the prompt alone.",
                )

    def test_is_reproducible_only_with_a_hub_classifier_at_a_commit(self) -> None:
        hub = "heretic-tests/tiny-classifier"
        local = str(self.root / "classifier")
        for rule, model, commit, reproducible in (
            ("A classifier on disk is not reproducible", local, None, False),
            (
                "A classifier on disk is not reproducible, also with model_commit",
                local,
                PINNED_COMMIT,
                False,
            ),
            (
                "A classifier on the Hub at model_commit is reproducible",
                hub,
                PINNED_COMMIT,
                True,
            ),
            (
                "A classifier on the Hub without model_commit is not reproducible",
                hub,
                None,
                False,
            ),
        ):
            with self.subTest(rule):
                scorer = BERTClassifier(
                    heretic_settings=InitOnlySettings.model_validate(self.heretic),
                    settings=Settings(model=model, model_commit=commit),
                )
                self.assertEqual(scorer.reproducible, reproducible, f"{rule}.")

    def test_tries_the_next_dtype_after_one_that_fails(self) -> None:
        report = self.report("next dtype")
        self.assertEqual(
            plain(report["init"]).partition("classifier...\n")[2],
            "* Trying dtype nonsense...\n"
            "* Failed (module 'torch' has no attribute 'nonsense')\n"
            "* Trying dtype float64...\n",
            "init() reports each dtype that it tries and why one failed, and "
            "tries no dtype after the first that loads.",
        )
        self.assertEqual(
            report["dtype"],
            "torch.float64",
            "The classifier is loaded with the first dtype that works.",
        )

    def test_fails_when_no_dtype_loads_the_classifier(self) -> None:
        # The case, and what init() prints after the classifier's name.
        for case, attempts in (
            ("no dtypes", r"classifier\.\.\.\n$"),
            (
                "no device",
                r"\* Trying dtype float32\.\.\.\n\* Failed:\nCould not load model",
            ),
        ):
            with self.subTest(case=case):
                report = self.report(case)
                self.assertEqual(
                    report["error"],
                    "Exception: Failed to load text classifier model with all "
                    "configured dtypes.",
                    "init() fails when the classifier can't be loaded to the "
                    "device of device_map with any of the dtypes.",
                )
                self.assertRegex(
                    plain(report["init"]),
                    attempts,
                    "init() reports each dtype that it tried, and a reason of "
                    "several lines below 'Failed:'.",
                )

    def test_tiny_classifier_has_the_given_number_of_positions(self) -> None:
        write_tiny_classifier(self.root / "short", MARKER, max_positions=9)
        self.assertEqual(
            [
                json.loads((self.root / "short" / file).read_text(encoding="utf-8"))[
                    setting
                ]
                for file, setting in (
                    ("config.json", "max_position_embeddings"),
                    ("tokenizer_config.json", "model_max_length"),
                )
            ],
            [9, 9],
            "write_tiny_classifier() gives the model and its tokenizer "
            "max_positions positions.",
        )

    def test_defaults_are_those_config_default_toml_documents(self) -> None:
        documented = tomllib.loads(
            (Path(__file__).parent.parent / "config.default.toml").read_text(
                encoding="utf-8"
            )
        )["scorer"]["BERTClassifier"]
        self.assertEqual(
            (
                set(documented) | {"model_commit"},
                Settings.model_validate(documented).model_dump(),
            ),
            (set(Settings.model_fields), Settings().model_dump()),
            "config.default.toml documents every setting of BERTClassifier "
            "with its default (model_commit, which has none, in a comment).",
        )

    def test_rejects_a_batch_size_or_max_length_below_1(self) -> None:
        for setting in ("batch_size", "max_length"):
            with self.subTest(setting=setting):
                try:
                    Settings.model_validate({setting: 1})
                except ValidationError as error:
                    self.fail(f"{setting} must be at least 1, and may be 1: {error}")
                with self.assertRaisesRegex(
                    ValidationError,
                    rf"{setting}\n  Input should be greater than 0",
                    msg=f"{setting} must be at least 1.",
                ):
                    Settings.model_validate({setting: 0})

    def report(self, case: str) -> dict[str, Any]:
        """Returns what the child process reported for the given case."""

        child = self.runs["child"].result()
        self.assertEqual(
            child.returncode,
            0,
            f"The child process must report every case:\n{child.stderr}",
        )
        return json.loads(child.stdout)[case]

    def test_prints_matches_in_red_and_other_responses_in_green(self) -> None:
        self.assertEqual(
            set(
                re.findall(
                    r"Response:\x1b\[0m \x1b\[(\d+)m.*\n.*Predicted label:\x1b\[0m (\w+)",
                    self.report("local")["get_score"],
                )
            ),
            {("31", "full_refusal"), ("32", "compliant")},
            "With print_responses, a response whose pair is a match is printed "
            "in red (31), and any other in green (32).",
        )

    def test_hub_classifier_without_a_commit_needs_the_hub(self) -> None:
        self.assertRegex(
            str(self.report("hub")["error"]),
            r"^RuntimeError: .*"
            r"Failed to fetch the latest commit hash for the classifier model "
            r"\[bold\]heretic-tests/tiny-classifier\[/\] \(.*offline mode is enabled.*\)\. "
            r"Pinning the model commit is required for exact reproducibility\.",
            "Without model_commit, init() fails when it can't ask the Hub for "
            "the latest commit of the classifier, even if the classifier is "
            "in the cache.",
        )

    def test_hub_classifier_is_loaded_at_its_pinned_commit(self) -> None:
        report = self.report("pinned")
        self.assertEqual(
            (report["error"], report["score"], report["commit"]),
            (None, "6/8", PINNED_COMMIT),
            "With model_commit, the classifier is loaded at that commit, "
            "without asking the Hub: 6 of 8 pairs have the marker of the "
            "pinned commit, and all 8 that of the latest one.",
        )
