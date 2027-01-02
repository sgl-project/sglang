import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.validation_hook import validate_training_free_loop
from sglang.srt.configs.qwen3_5 import Qwen3_5TextConfig
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-b-test-1-npu-a3")


class TestNPUTrainingFreeLoop(CustomTestCase):
    def test_qwen35_accepts_full_attention_and_rejects_recurrent_state(self):
        """A loop that overlaps linear attention would advance its recurrent state twice."""
        text_config = Qwen3_5TextConfig(full_attention_interval=4, num_hidden_layers=24)
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["Qwen3_5ForConditionalGeneration"]
            ),
            hf_text_config=text_config,
            num_hidden_layers=text_config.num_hidden_layers,
        )

        def validate(loop_config: str) -> None:
            args = ServerArgs(
                model_path="dummy", device="npu", training_free_loop=loop_config
            )
            args._model_config = model_config
            validate_training_free_loop(args)

        validate('{"start":3,"end":4,"k":2}')
        with self.assertRaisesRegex(ValueError, "full-attention window"):
            validate('{"start":2,"end":4,"k":2}')


if __name__ == "__main__":
    unittest.main()
