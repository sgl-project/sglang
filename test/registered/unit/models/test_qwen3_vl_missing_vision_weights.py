"""
Unit tests for the missing-vision-weights check in the Qwen3-VL / Qwen3.5 loaders.

A text-only checkpoint whose config still declares a vision tower used to load
without error, leaving the tower uninitialized for the multimodal warmup request
and every image request. The initial load now raises instead; later load_weights
calls (partial updates such as RL weight sync) are not checked, including after a
presharded cache hit, and neither are workers that never run the tower
(encoder-disaggregated language workers, PD decode workers without role switch).

Related: https://github.com/sgl-project/sglang/issues/26745
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn

from sglang.srt.models.qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeForConditionalGeneration,
)
from sglang.srt.models.qwen3_vl import Qwen3VLForConditionalGeneration

TEXT_PARAM = "model.embed_tokens.weight"
VISUAL_PARAM = "visual.patch_embed.proj.weight"
TEXT_CKPT = ("model.language_model.embed_tokens.weight", torch.ones(4, 2))
VISUAL_CKPT = ("model.visual.patch_embed.proj.weight", torch.ones(4, 2))


def _param(shape):
    param = nn.Parameter(torch.zeros(shape), requires_grad=False)
    param.weight_loader = lambda p, w, shard_id=None: p.data.copy_(w)
    return param


class _Holder(nn.Module):
    """A module tree whose parameter names match the Qwen3-VL layout."""

    _check_vision_weights_loaded = (
        Qwen3VLForConditionalGeneration._check_vision_weights_loaded
    )
    post_load_weights = Qwen3VLForConditionalGeneration.post_load_weights
    mark_initial_weights_loaded = (
        Qwen3VLForConditionalGeneration.mark_initial_weights_loaded
    )
    is_unused_checkpoint_weight = staticmethod(
        Qwen3_5ForCausalLM.is_unused_checkpoint_weight
    )

    def __init__(self, param_names, **config):
        super().__init__()
        for full_name in param_names:
            *path, leaf = full_name.split(".")
            module = self
            for part in path:
                if not hasattr(module, part):
                    module.add_module(part, nn.Module())
                module = getattr(module, part)
            module.register_parameter(leaf, _param((4, 2)))
        if not hasattr(self, "visual"):
            self.visual = None  # language_model_only builds no tower
        self.config = SimpleNamespace(
            tie_word_embeddings=False,
            num_experts=2,
            encoder_only=False,
            **config,
        )
        self.pp_group = SimpleNamespace(is_last_rank=True)
        self.pooler = None
        self.enable_shared_expert_fusion = False
        self.num_fused_shared_experts = 0
        self._initial_weights_loaded = False


LOADERS = {
    "qwen3_vl": Qwen3VLForConditionalGeneration.load_weights,
    "qwen3_5": Qwen3_5ForConditionalGeneration.load_weights,
    "qwen3_5_moe": Qwen3_5MoeForConditionalGeneration.load_weights,
}


def _disagg(
    language_only=False,
    enable_adaptive_dispatch_to_encoder=False,
    language_model_only=False,
    disaggregation_mode="null",
    enable_pd_role_switch=False,
):
    return SimpleNamespace(
        language_only=language_only,
        enable_adaptive_dispatch_to_encoder=enable_adaptive_dispatch_to_encoder,
        language_model_only=language_model_only,
        disaggregation_mode=disaggregation_mode,
        enable_pd_role_switch=enable_pd_role_switch,
    )


class TestMissingVisionWeights(unittest.TestCase):
    def setUp(self):
        # The worker-role check reads the published disagg config.
        self.disagg = _disagg()
        for target in (
            "sglang.srt.models.qwen3_vl.get_disagg",
            "sglang.srt.runtime_context.get_disagg",
        ):
            patcher = mock.patch(target, lambda: self.disagg)
            patcher.start()
            self.addCleanup(patcher.stop)

    def assert_checked(self, checked):
        for label, load_weights in LOADERS.items():
            with self.subTest(label, disagg=self.disagg):
                model = _Holder([TEXT_PARAM, VISUAL_PARAM])
                if checked:
                    with self.assertRaisesRegex(ValueError, "language_model_only"):
                        load_weights(model, [TEXT_CKPT])
                else:
                    load_weights(model, [TEXT_CKPT])

    def test_text_only_checkpoint_is_rejected(self):
        for label, load_weights in LOADERS.items():
            with self.subTest(label):
                model = _Holder([TEXT_PARAM, VISUAL_PARAM])
                with self.assertRaisesRegex(ValueError, "language_model_only"):
                    load_weights(model, [TEXT_CKPT])

    def test_full_checkpoint_loads(self):
        for label, load_weights in LOADERS.items():
            with self.subTest(label):
                model = _Holder([TEXT_PARAM, VISUAL_PARAM])
                load_weights(model, [TEXT_CKPT, VISUAL_CKPT])
                loaded = model.visual.patch_embed.proj.weight
                self.assertTrue(torch.equal(loaded, VISUAL_CKPT[1]))

    def test_text_only_update_after_full_load(self):
        for label, load_weights in LOADERS.items():
            with self.subTest(label):
                model = _Holder([TEXT_PARAM, VISUAL_PARAM])
                load_weights(model, [TEXT_CKPT, VISUAL_CKPT])
                load_weights(model, [TEXT_CKPT])

    def test_text_only_update_after_loader_without_load_weights(self):
        # Dummy / sharded-state / remote loaders call post_load_weights instead.
        for label, load_weights in LOADERS.items():
            with self.subTest(label):
                model = _Holder([TEXT_PARAM, VISUAL_PARAM])
                model.post_load_weights()
                load_weights(model, [TEXT_CKPT])

    def test_language_model_only_has_no_tower(self):
        for label, load_weights in LOADERS.items():
            with self.subTest(label):
                model = _Holder([TEXT_PARAM])
                load_weights(model, [TEXT_CKPT])

    def test_text_only_update_after_presharded_cache_hit(self):
        # --load-format presharded restores the dump without load_weights and
        # calls mark_initial_weights_loaded instead.
        for label, load_weights in LOADERS.items():
            with self.subTest(label):
                model = _Holder([TEXT_PARAM, VISUAL_PARAM])
                model.mark_initial_weights_loaded()
                load_weights(model, [TEXT_CKPT])

    def test_encoder_disaggregated_language_worker_is_not_checked(self):
        # The encoder instance runs the tower and sends embeddings.
        self.disagg = _disagg(language_only=True)
        self.assert_checked(False)

    def test_adaptive_dispatch_language_worker_is_checked(self):
        # It still runs the tower for the requests it keeps.
        self.disagg = _disagg(
            language_only=True, enable_adaptive_dispatch_to_encoder=True
        )
        self.assert_checked(True)

    def test_decode_worker_is_not_checked(self):
        # A PD decode worker embeds nothing.
        self.disagg = _disagg(disaggregation_mode="decode")
        self.assert_checked(False)

    def test_decode_worker_with_role_switch_is_checked(self):
        # --enable-pd-role-switch lets it become a prefill worker at runtime.
        self.disagg = _disagg(disaggregation_mode="decode", enable_pd_role_switch=True)
        self.assert_checked(True)

    def test_decode_worker_with_role_switch_and_encoder_is_not_checked(self):
        # After a switch to prefill, the encoder instance still runs the tower.
        self.disagg = _disagg(
            disaggregation_mode="decode", enable_pd_role_switch=True, language_only=True
        )
        self.assert_checked(False)

    def test_decode_worker_with_role_switch_and_adaptive_dispatch_is_checked(self):
        self.disagg = _disagg(
            disaggregation_mode="decode",
            enable_pd_role_switch=True,
            language_only=True,
            enable_adaptive_dispatch_to_encoder=True,
        )
        self.assert_checked(True)


if __name__ == "__main__":
    unittest.main()
