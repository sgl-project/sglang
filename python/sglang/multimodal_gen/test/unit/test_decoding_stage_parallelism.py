import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from sglang.multimodal_gen.runtime.pipelines_core.stages.base import (
    StageParallelismType,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.decoding import (
    DecodingStage,
    _to_unit_range,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.denoising_av import (
    LTX2RefinementStage,
)


class FakeVAE(nn.Module):
    def decode(self, latents):
        return latents


class TestDecodingStageParallelism(unittest.TestCase):
    def test_component_use_honors_decode_precision_override(self):
        stage = DecodingStage(FakeVAE())
        server_args = SimpleNamespace(
            component_precisions={},
            pipeline_config=SimpleNamespace(
                vae_precision="fp32",
                vae_decode_precision="bf16",
            ),
        )

        [component_use] = stage.component_uses(server_args)

        self.assertEqual(component_use.target_dtype, torch.bfloat16)

    def test_component_use_honors_exact_component_precision(self):
        stage = DecodingStage(FakeVAE())
        server_args = SimpleNamespace(
            component_precisions={"vae": "fp16"},
            pipeline_config=SimpleNamespace(
                vae_precision="fp32",
                vae_decode_precision="bf16",
            ),
        )

        [component_use] = stage.component_uses(server_args)

        self.assertEqual(component_use.target_dtype, torch.float16)

    def test_cfg_parallel_uses_replicated_decode_when_decode_group_has_multiple_ranks(
        self,
    ):
        stage = object.__new__(DecodingStage)
        stage.vae = SimpleNamespace(use_parallel_decode=True)

        with (
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.decoding.get_global_server_args",
                return_value=SimpleNamespace(enable_cfg_parallel=True),
            ),
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.decoding.model_parallel_is_initialized",
                return_value=True,
            ),
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.decoding.get_decode_parallel_world_size",
                return_value=2,
            ),
        ):
            self.assertEqual(
                stage.parallelism_type,
                StageParallelismType.REPLICATED,
            )

    def test_torch_compile_decode_cache_is_replaced_for_new_vae_instance(self):
        vae = FakeVAE()
        stage = DecodingStage(vae)
        server_args = SimpleNamespace(enable_torch_compile=True)

        with patch(
            "torch.compile",
            side_effect=lambda fn, **_: fn,
        ) as compile_fn:
            compiled_vae_decode = stage._get_vae_decode_fn(vae, server_args)
            self.assertIs(
                stage._get_vae_decode_fn(vae, server_args), compiled_vae_decode
            )
            self.assertEqual(compile_fn.call_count, 1)

            new_vae = FakeVAE()
            new_compiled_vae_decode = stage._get_vae_decode_fn(new_vae, server_args)
            self.assertIsNot(new_compiled_vae_decode, compiled_vae_decode)
            self.assertEqual(compile_fn.call_count, 2)
            self.assertEqual(stage._compiled_vae_decode.target_id, id(new_vae))
            self.assertIs(
                stage._compiled_vae_decode.compiled_module, new_compiled_vae_decode
            )

    def test_cfg_parallel_keeps_main_rank_decode_without_parallel_decode(self):
        stage = object.__new__(DecodingStage)
        stage.vae = SimpleNamespace(use_parallel_decode=False)

        with (
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.decoding.get_global_server_args",
                return_value=SimpleNamespace(enable_cfg_parallel=True),
            ),
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.decoding.model_parallel_is_initialized",
                return_value=True,
            ),
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.decoding.get_decode_parallel_world_size",
                return_value=2,
            ),
        ):
            self.assertEqual(
                stage.parallelism_type,
                StageParallelismType.MAIN_RANK_ONLY,
            )

    def test_cfg_parallel_keeps_main_rank_decode_when_decode_group_is_single_rank(
        self,
    ):
        stage = object.__new__(DecodingStage)
        stage.vae = SimpleNamespace(use_parallel_decode=True)

        with (
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.decoding.get_global_server_args",
                return_value=SimpleNamespace(enable_cfg_parallel=True),
            ),
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.decoding.model_parallel_is_initialized",
                return_value=True,
            ),
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.decoding.get_decode_parallel_world_size",
                return_value=1,
            ),
        ):
            self.assertEqual(
                stage.parallelism_type,
                StageParallelismType.MAIN_RANK_ONLY,
            )

    def test_non_cfg_parallel_keeps_replicated_decode(self):
        stage = object.__new__(DecodingStage)
        stage.vae = SimpleNamespace(use_parallel_decode=True)

        with patch(
            "sglang.multimodal_gen.runtime.pipelines_core.stages.decoding.get_global_server_args",
            return_value=SimpleNamespace(enable_cfg_parallel=False),
        ):
            self.assertEqual(
                stage.parallelism_type,
                StageParallelismType.REPLICATED,
            )

    @staticmethod
    def _configure_ltx2_refinement_stage(stage, *, use_parallel_decode: bool) -> None:
        stage.transformer = None
        stage.pipeline = None
        stage._fsdp_shard_width_cache = None
        stage.server_args = SimpleNamespace(
            enable_cfg_parallel=True,
            sp_degree=1,
            hsdp_shard_dim=1,
            should_use_fsdp_for_component=lambda _: False,
        )
        stage.vae = SimpleNamespace(use_parallel_decode=use_parallel_decode)

    def test_ltx2_refinement_broadcasts_when_decode_uses_all_ranks(self):
        stage = object.__new__(LTX2RefinementStage)
        self._configure_ltx2_refinement_stage(stage, use_parallel_decode=True)

        with (
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.denoising_av.model_parallel_is_initialized",
                return_value=True,
            ),
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.denoising_av.get_decode_parallel_world_size",
                return_value=2,
            ),
        ):
            self.assertEqual(
                stage.parallelism_type,
                StageParallelismType.MAIN_RANK_ONLY_AND_SEND_TO_OTHERS,
            )

    def test_ltx2_refinement_stays_main_rank_only_without_parallel_decode(self):
        stage = object.__new__(LTX2RefinementStage)
        self._configure_ltx2_refinement_stage(stage, use_parallel_decode=False)

        with (
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.denoising_av.model_parallel_is_initialized",
                return_value=True,
            ),
            patch(
                "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.ltx_2.denoising_av.get_decode_parallel_world_size",
                return_value=2,
            ),
        ):
            self.assertEqual(
                stage.parallelism_type,
                StageParallelismType.MAIN_RANK_ONLY,
            )


class TestToUnitRange(unittest.TestCase):
    def test_in_place_matches_out_of_place(self):
        image = torch.tensor([-1.5, -1.0, 0.0, 1.0, 1.5])
        expected = (image / 2 + 0.5).clamp(0, 1)

        result = _to_unit_range(image.clone(), in_place=True)

        torch.testing.assert_close(result, expected)

    def test_in_place_mutates_the_input_tensor(self):
        image = torch.tensor([-1.0, 0.0, 1.0])
        result = _to_unit_range(image, in_place=True)

        self.assertIs(result, image)
        torch.testing.assert_close(image, torch.tensor([0.0, 0.5, 1.0]))

    def test_default_does_not_mutate_the_input_tensor(self):
        image = torch.tensor([-1.0, 0.0, 1.0])
        result = _to_unit_range(image)

        self.assertIsNot(result, image)
        torch.testing.assert_close(image, torch.tensor([-1.0, 0.0, 1.0]))

    def test_in_place_accepts_inference_output_outside_inference_mode(self):
        with torch.inference_mode():
            image = torch.tensor([-1.5, -1.0, 0.0, 1.0, 1.5])
        self.assertTrue(image.is_inference())
        expected = (image / 2 + 0.5).clamp(0, 1)

        with torch.inference_mode(False), torch.no_grad():
            result = _to_unit_range(image, in_place=True)

        self.assertIs(result, image)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
