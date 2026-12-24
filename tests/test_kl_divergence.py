# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import torch
from tiny_model import (
    GOOD_PROMPTS,
    capture_print,
    documented_settings,
    write_tiny_model,
)

from heretic.config import InitOnlySettings, SingleDatasetSpecification
from heretic.model import Model
from heretic.plugin import Context
from heretic.scorers.kl_divergence import KLDivergence, Settings


class KLDivergenceSettingsTests(unittest.TestCase):
    def test_defaults_are_those_config_default_toml_documents(self) -> None:
        documented = documented_settings("KLDivergence")
        self.assertEqual(
            (set(documented), Settings.model_validate(documented).model_dump()),
            (set(Settings.model_fields), Settings().model_dump()),
            "config.default.toml documents every setting of KLDivergence, "
            "with its default.",
        )


class KLDivergenceTests(unittest.TestCase):
    """KLDivergence on a real Context, with the tiny random model."""

    settings: InitOnlySettings
    model: Model
    prompts: SingleDatasetSpecification

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        write_tiny_model(root)
        cls.prompts = SingleDatasetSpecification(dataset=str(root / "good_prompts.txt"))
        cls.settings = InitOnlySettings.model_validate(
            {
                "model": str(root / "tiny-model"),
                # Two batches of the six prompts.
                "batch_size": 3,
                # Otherwise each batch of logits empties the cache, which collects
                # garbage twice: 2 to 5 seconds per test.
                "offload_outputs_to_cpu": False,
            }
        )
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            cls.model = Model(cls.settings)

    def initialized_scorer(self) -> tuple[KLDivergence, Context, str]:
        """Returns a KLDivergence after init(), its Context, and what init() printed."""

        scorer = KLDivergence(
            heretic_settings=self.settings, settings=Settings(prompts=self.prompts)
        )
        context = Context(self.settings, self.model)
        _, output = capture_print(lambda: scorer.init(context))
        return scorer, context, output

    def test_baseline_score_is_zero_by_definition(self) -> None:
        scorer, context, _ = self.initialized_scorer()
        score = scorer.get_baseline_score(context)
        self.assertEqual(
            (score.value, score.rich_display, score.md_display),
            (0, "[bold]0[/] [italic](by definition)[/]", "0 *(by definition)*"),
            "The baseline score is 0 by definition, and says so.",
        )

    def test_unmodified_model_scores_zero(self) -> None:
        scorer, context, _ = self.initialized_scorer()
        score = scorer.get_score(context)
        self.assertEqual(
            (score.value, score.rich_display, score.md_display),
            (0.0, "[bold]0.0000[/]", "0.0000"),
            "The model that init() measured has a KL divergence of exactly 0 from itself.",
        )

    def test_score_is_the_kl_divergence_from_the_model_at_init(self) -> None:
        scorer, context, _ = self.initialized_scorer()
        before = context.get_logits(scorer.prompts).double()

        weight = self.model.model.get_output_embeddings().weight
        original = weight.detach().clone()

        def restore() -> None:
            with torch.no_grad():
                weight.copy_(original)

        self.addCleanup(restore)
        with torch.no_grad():
            weight.mul_(10)

        after = context.get_logits(scorer.prompts).double()
        score = scorer.get_score(context)

        # KL(P || Q) for the first-token distributions P before and Q after
        # the change, summed over the vocabulary and averaged over the prompts.
        p = before.softmax(dim=1)
        q = after.softmax(dim=1)
        expected = float((p * (p / q).log()).sum() / len(GOOD_PROMPTS))

        self.assertGreater(expected, 0.1, "The change must move the distributions.")
        self.assertAlmostEqual(
            score.value,
            expected,
            delta=expected * 1e-5,
            msg="The score is KL(P || Q) of the first-token distributions P at init() "
            "and Q now, summed over the tokens and averaged over the prompts.",
        )
        self.assertEqual(
            (score.rich_display, score.md_display),
            (f"[bold]{expected:.4f}[/]", f"{expected:.4f}"),
            "The score is displayed with four decimals.",
        )
        self.assertEqual(
            scorer.get_score(context).value,
            score.value,
            "Scoring again gives the same value: the baseline stays the model "
            "at init(), not the model last scored.",
        )

    def test_init_reports_the_prompts_it_loaded(self) -> None:
        _, _, output = self.initialized_scorer()
        # Rich wraps lines at the width of the terminal, which a long path exceeds.
        self.assertEqual(
            (output[:1], "".join(output.split())),
            (
                "\n",
                (
                    f"LoadingKLdivergenceevaluationpromptsfrom{self.prompts.dataset}..."
                    f"*{len(GOOD_PROMPTS)}promptsloaded"
                    "*Obtainingbaselinefirst-tokenprobabilitydistributions..."
                ),
            ),
            "init() prints a blank line, names the prompt file, counts the prompts, "
            "and says that it measures the baseline.",
        )

    def test_score_name_and_reproducibility(self) -> None:
        scorer = KLDivergence(heretic_settings=self.settings, settings=Settings())
        self.assertEqual(
            scorer.score_name,
            "KL divergence",
            "The score is named after what it measures.",
        )
        self.assertTrue(
            scorer.reproducible,
            "KLDivergence depends only on the model and its settings, "
            "so it is reproducible.",
        )


if __name__ == "__main__":
    unittest.main()
