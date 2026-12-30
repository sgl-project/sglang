"""Mistral-Large-4 on gfx942 captures breakable graphs for short prefills by default."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups import cuda_graph_hook
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_TOKENS = [4, 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024]


def _pixtral(text_arch):
    # The released checkpoint: the text model inside a Pixtral config.
    text = SimpleNamespace(architectures=[text_arch], model_type="text")
    return SimpleNamespace(
        architectures=["PixtralForConditionalGeneration"],
        model_type="pixtral",
        text_config=text,
    )


class TestMistralLarge4Gfx942PrefillGraphs(CustomTestCase):
    def _prefill(self, *, text_arch="MistralLarge4ForCausalLM", gfx942=True, **args):
        server_args = ServerArgs(model_path="dummy", **args)
        model_config = SimpleNamespace(
            hf_config=_pixtral(text_arch),
            is_multimodal=True,
            is_multimodal_breakable_cuda_graph_supported=True,
        )
        with (
            patch.object(
                cuda_graph_hook, "model_config_of", lambda _args: model_config
            ),
            patch(
                "sglang.srt.model_executor.cuda_graph_config.default_prefill_backend",
                return_value=Backend.DISABLED,
            ),
            override_platform(is_hip=True, is_cuda=False, is_gfx942=gfx942),
        ):
            cuda_graph_hook.parse_cuda_graph_config(server_args)
            cuda_graph_hook.apply_mistral_large_4_gfx942_prefill_graph_default(
                server_args
            )
            cuda_graph_hook.apply_cuda_graph_compatibility(server_args)
        return resolution_result(server_args, "cuda_graph_config").prefill

    def test_short_prefills_get_graphs(self):
        prefill = self._prefill()
        self.assertEqual(prefill.backend, Backend.BREAKABLE)
        self.assertEqual(prefill.bs, _TOKENS)

    def test_other_models_and_gpus_keep_the_rocm_default(self):
        for case in ({"gfx942": False}, {"text_arch": "DeepseekV3ForCausalLM"}):
            with self.subTest(**case):
                self.assertEqual(self._prefill(**case).backend, Backend.DISABLED)

    def test_prefill_graph_flags_win(self):
        for args in (
            {"disable_cuda_graph": True},
            {"disable_prefill_cuda_graph": True},
            {"cuda_graph_max_bs_prefill": 512},
            {"cuda_graph_config": {"prefill": {"backend": "disabled"}}},
        ):
            with self.subTest(**args):
                self.assertEqual(self._prefill(**args).backend, Backend.DISABLED)
        prefill = self._prefill(cuda_graph_backend_prefill="breakable")
        self.assertEqual(prefill.backend, Backend.BREAKABLE)
        self.assertIsNone(prefill.bs)
        # A decode flag is not a prefill graph flag.
        prefill = self._prefill(cuda_graph_max_bs_decode=64)
        self.assertEqual(prefill.backend, Backend.BREAKABLE)

    def test_unmeasured_setups_stay_eager(self):
        for args in (
            {"dp_size": 2},
            {"enable_lora": True},
            {"pp_size": 2},
            {"dcp_size": 2},
            {"enable_two_batch_overlap": True},
        ):
            with self.subTest(**args):
                self.assertEqual(self._prefill(**args).backend, Backend.DISABLED)


if __name__ == "__main__":
    unittest.main()
