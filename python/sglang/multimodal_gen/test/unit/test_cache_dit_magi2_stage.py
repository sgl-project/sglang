# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MAGI-2-Preview Cache-DiT wiring in Magi2DenoisingStage."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.denoising import (
    Magi2DenoisingStage,
)


def _make_stage(*, refiner_only: bool = False, should_use_guidance: bool = True, cfg_parallel: bool = False):
    stage = Magi2DenoisingStage.__new__(Magi2DenoisingStage)
    stage.refiner_only = refiner_only
    stage.guidance_key = "refiner" if refiner_only else ""
    stage.server_args = SimpleNamespace(
        enable_cfg_parallel=cfg_parallel,
        pipeline_config=SimpleNamespace(should_use_guidance=should_use_guidance),
    )
    return stage


class TestMagi2DenoisingStageCacheDit(unittest.TestCase):
    def test_refiner_stage_never_requests_cache_dit(self):
        preview = _make_stage(refiner_only=False)
        refiner = _make_stage(refiner_only=True)
        batch = SimpleNamespace(
            sampling_params=SimpleNamespace(
                enable_cache_dit=True,
                attention_backend_override=None,
                skip_softmax_params=None,
            )
        )
        with patch(
            "sglang.multimodal_gen.runtime.pipelines_core.stages.denoising.envs.SGLANG_CACHE_DIT_ENABLED",
            True,
        ):
            self.assertTrue(preview._cache_dit_requested())
            self.assertTrue(preview._cache_dit_requested_for_batch(batch))
            self.assertFalse(refiner._cache_dit_requested())
            self.assertFalse(refiner._cache_dit_requested_for_batch(batch))

    def test_separate_cfg_tracks_audio_only_guidance_and_cfg_parallel(self):
        # Even when video guidance_scale <= 1.0 (do_classifier_free_guidance=False),
        # MAGI-2 runs cond + uncond when should_use_guidance and negative_prompt_embeds exist.
        stage = _make_stage(should_use_guidance=True, cfg_parallel=False)
        batch_with_neg = SimpleNamespace(
            do_classifier_free_guidance=False,
            negative_prompt_embeds=["neg_tensor"],
        )
        batch_without_neg = SimpleNamespace(
            do_classifier_free_guidance=True,
            negative_prompt_embeds=[],
        )
        self.assertTrue(stage._cache_dit_has_separate_cfg(batch_with_neg))
        self.assertFalse(stage._cache_dit_has_separate_cfg(batch_without_neg))

        stage_cfg_par = _make_stage(should_use_guidance=True, cfg_parallel=True)
        self.assertFalse(stage_cfg_par._cache_dit_has_separate_cfg(batch_with_neg))

    def test_forward_invokes_cache_dit_and_torch_compile_before_denoise(self):
        stage = _make_stage(refiner_only=False)
        stage._offload_for_torch_compile_warmup = MagicMock(return_value=nullcontext())
        stage._maybe_enable_cache_dit_and_torch_compile = MagicMock()
        stage._denoise = MagicMock(return_value="done")

        batch = SimpleNamespace(
            timesteps=[999, 500, 100],
            extra={"magi2_enable_refiner": False},
            sampling_params=SimpleNamespace(
                attention_backend_override=None,
                skip_softmax_params=None,
            ),
        )
        with patch(
            "sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.denoising.set_forward_context",
            return_value=nullcontext(),
        ):
            out = stage.forward(batch, stage.server_args)

        self.assertEqual(out, "done")
        stage._maybe_enable_cache_dit_and_torch_compile.assert_called_once_with(
            3, batch
        )
        stage._denoise.assert_called_once_with(batch, stage.server_args)

    def test_first_block_unwrap_handles_cached_and_compiled_blocks(self):
        # Plain / OptimizedModule-style block exposes .attention directly (no transformer_blocks)
        compiled_block = SimpleNamespace(
            attention=SimpleNamespace(linear_qkv=SimpleNamespace(weight=SimpleNamespace(dtype="bf16")))
        )
        # Cache-DiT CachedBlocks wraps blocks in .transformer_blocks
        cached_block = SimpleNamespace(transformer_blocks=[compiled_block])

        for blk in (compiled_block, cached_block):
            first = blk.transformer_blocks[0] if hasattr(blk, "transformer_blocks") else blk
            self.assertEqual(first.attention.linear_qkv.weight.dtype, "bf16")


if __name__ == "__main__":
    unittest.main()
