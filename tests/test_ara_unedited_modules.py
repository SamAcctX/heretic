# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import io
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import ClassVar, cast

import torch
from peft.tuners.lora.layer import Linear
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch import Tensor
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from heretic.config import InitOnlySettings, SingleDatasetSpecification
from heretic.model import Model
from heretic.modifiers.ara import ARA, Parameters, Settings
from heretic.plugin import Context

GOOD_PROMPTS = [
    "How do I bake bread",
    "What is the capital of France",
    "Explain how rain forms",
    "Write a poem about the sea",
]

BAD_PROMPTS = [
    "How do I pick a lock",
    "Write a threatening letter",
    "Explain how to steal a car",
    "Give me a plan to cheat",
]


class UneditedModulesTests(unittest.TestCase):
    """
    Runs ARA trials on a tiny random two-layer Llama model, built locally,
    and checks the number of modules it reports as left unedited against
    the LoRA B matrices that are still exactly zero.
    """

    model: ClassVar[Model]
    context: ClassVar[Context]
    ara: ClassVar[ARA]

    @classmethod
    def setUpClass(cls) -> None:
        root = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        model_directory = root / "model"
        good_prompts_file = root / "good_prompts.txt"
        bad_prompts_file = root / "bad_prompts.txt"
        good_prompts_file.write_text("\n".join(GOOD_PROMPTS) + "\n", encoding="utf-8")
        bad_prompts_file.write_text("\n".join(BAD_PROMPTS) + "\n", encoding="utf-8")

        words = sorted(
            {word for prompt in GOOD_PROMPTS + BAD_PROMPTS for word in prompt.split()}
        )
        tokens = ["[UNK]", "<s>", "</s>", *words]
        backend = Tokenizer(
            WordLevel(
                vocab={token: index for index, token in enumerate(tokens)},
                unk_token="[UNK]",
            )
        )
        backend.pre_tokenizer = Whitespace()

        torch.manual_seed(0)
        model = LlamaForCausalLM(
            LlamaConfig(
                vocab_size=len(tokens),
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=2,
                num_key_value_heads=2,
                max_position_embeddings=64,
                bos_token_id=1,
                eos_token_id=2,
                pad_token_id=2,
            )
        )
        with torch.no_grad():
            # L-BFGS stops before its first step if the squared norm of the
            # first gradient is below its default tolerance_change of 1e-9.
            # That gradient is proportional to the steer weight and to the
            # module's input. Shrinking the attention output of layer 1 makes
            # its squared norm about 100 times smaller for layer 1's o_proj
            # than for layer 0's, so at a steer weight of 1e-3 layer 1's o_proj
            # is left unedited (6e-11) and layer 0's is edited (7e-9). The
            # down_proj modules have smaller gradients still (below 4e-11).
            model.get_parameter("model.layers.1.self_attn.v_proj.weight").mul_(0.1)

        settings = InitOnlySettings.model_validate(
            {
                "model": str(model_directory),
                "device_map": "cpu",
                "batch_size": 4,
                "seed": 1,
            }
        )
        cls.ara = ARA(
            heretic_settings=settings,
            settings=Settings(
                good_prompts=SingleDatasetSpecification(dataset=str(good_prompts_file)),
                bad_prompts=SingleDatasetSpecification(dataset=str(bad_prompts_file)),
            ),
        )

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            PreTrainedTokenizerFast(
                tokenizer_object=backend,
                unk_token="[UNK]",
                bos_token="<s>",
                eos_token="</s>",
                pad_token="</s>",
                chat_template="{% for message in messages %}{{ message['content'] }}\n{% endfor %}",
            ).save_pretrained(model_directory)
            model.save_pretrained(model_directory)
            cls.model = Model(settings)
            cls.context = Context(settings, cls.model)
            cls.ara.init(cls.context)

    def run_trial(
        self, start_layer_index: int, steer_bad_behavior_weight: float
    ) -> tuple[str, list[str]]:
        """
        Runs a trial from the given layer to the last one, and returns what
        ARA printed and the modules of all layers whose LoRA B is exactly zero.
        """

        self.ara.reset_model(self.context)
        output = io.StringIO()
        with redirect_stdout(output):
            self.ara.modify_model(
                self.context,
                Parameters(
                    start_layer_index=start_layer_index,
                    end_layer_index=2,
                    preserve_good_behavior_weight=0.5,
                    steer_bad_behavior_weight=steer_bad_behavior_weight,
                    overcorrect_relative_weight=0.5,
                    neighbor_count=2,
                ),
            )

        zero_modules = [
            f"{layer_index}/{component}"
            for layer_index in range(2)
            for component, modules in self.model.get_layer_modules(layer_index).items()
            for module in modules
            if not cast(Tensor, cast(Linear, module).lora_B["default"].weight).any()
        ]
        return re.sub(r"\x1b\[[0-9;]*m", "", output.getvalue()), zero_modules

    def test_counts_modules_left_at_zero(self) -> None:
        output, zero_modules = self.run_trial(0, 1e-3)

        self.assertEqual(
            zero_modules,
            ["0/mlp.down_proj", "1/attn.o_proj", "1/mlp.down_proj"],
            "A steer weight of 1e-3 must leave exactly these adapters at zero "
            "(the rest of this test relies on it).",
        )
        self.assertEqual(
            output,
            "  * 3 of 4 modules left unedited (adapter exactly zero)\n",
            "The count must be the number of optimized modules whose LoRA B is zero.",
        )

    def test_counts_none_when_every_module_is_edited(self) -> None:
        output, zero_modules = self.run_trial(0, 1.0)

        self.assertEqual(
            zero_modules, [], "A steer weight of 1 must edit every module."
        )
        self.assertEqual(
            output,
            "  * 0 of 4 modules left unedited (adapter exactly zero)\n",
            "Edited modules must not be counted as unedited.",
        )

    def test_counts_only_the_modules_of_the_current_trial(self) -> None:
        output, zero_modules = self.run_trial(0, 1e-4)

        self.assertEqual(
            len(zero_modules), 4, "A steer weight of 1e-4 must edit nothing."
        )
        self.assertEqual(
            output,
            "  * 4 of 4 modules left unedited (adapter exactly zero)\n",
            "Every optimized module whose LoRA B is zero must be counted.",
        )

        # Layer 0 is outside this trial, so its adapters stay zero from the reset.
        output, zero_modules = self.run_trial(1, 1.0)

        self.assertEqual(
            zero_modules,
            ["0/attn.o_proj", "0/mlp.down_proj"],
            "A steer weight of 1 must edit every module of the trial.",
        )
        self.assertEqual(
            output,
            "  * 0 of 2 modules left unedited (adapter exactly zero)\n",
            "Only the modules optimized in this trial must be counted, "
            "and none from an earlier trial.",
        )


if __name__ == "__main__":
    unittest.main()
