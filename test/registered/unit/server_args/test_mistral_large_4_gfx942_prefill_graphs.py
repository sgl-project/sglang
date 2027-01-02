"""Mistral-Large-4 on gfx942 captures breakable graphs for short prefills by default."""

import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.cuda_graph_hook import handle_cuda_graph_config
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd")


class TestMistralLarge4Gfx942PrefillGraphs(CustomTestCase):
    def _prefill(self, **flags):
        args = ServerArgs(model_path="dummy", **flags)
        # The released checkpoint hosts the text model in a Pixtral config.
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["PixtralForConditionalGeneration"],
                text_config=SimpleNamespace(architectures=["MistralLarge4ForCausalLM"]),
            ),
            is_multimodal=True,
            is_multimodal_breakable_cuda_graph_supported=True,
        )
        with override_platform(is_hip=True, is_cuda=False, is_gfx942=True):
            handle_cuda_graph_config(args)
        return resolution_result(args, "cuda_graph_config").prefill

    def test_short_prefills_get_graphs_within_the_token_limits(self):
        for flags, largest in (
            ({}, 1024),
            ({"chunked_prefill_size": 300}, 256),
            ({"max_total_tokens": 600, "chunked_prefill_size": -1}, 512),
        ):
            with self.subTest(**flags):
                prefill = self._prefill(**flags)
                self.assertEqual(prefill.backend, Backend.BREAKABLE)
                self.assertEqual((max(prefill.bs), prefill.max_bs), (largest,) * 2)

    def test_flags_and_unmeasured_setups_stay_eager(self):
        for flags in (
            {"disable_prefill_cuda_graph": True},
            {"cuda_graph_max_bs_prefill": 512},
            {"disable_cuda_graph_padding": True},
            {"tp_size": 4, "attn_dp_size": 4},
            {"enable_lora": True},
            {"device": "cpu"},
            {"chunked_prefill_size": 2},
        ):
            with self.subTest(**flags):
                self.assertEqual(self._prefill(**flags).backend, Backend.DISABLED)


if __name__ == "__main__":
    unittest.main()
