"""CPU unit tests verifying ``--disable-multimodal`` skips VLM vision towers."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn
from transformers import PretrainedConfig

from sglang.srt.layers.dp_attention import multimodal_encoder_runs_here
from sglang.srt.managers.mm_utils import require_vision_tower
from sglang.srt.model_loader.loader import _skipped_vision_weight_prefixes
from sglang.srt.multimodal.vision_warmup import warmup_vision_encoder
from sglang.srt.runtime_context import (
    get_context,
    get_parallel,
    is_multimodal_disabled,
    reset_context,
    should_skip_vision_tower,
)
from sglang.srt.weight_cache.config import build_load_spec
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


@contextlib.contextmanager
def _runtime_ctx(**server_args):
    with (
        get_context().override_server_args(tp_size=2, **server_args),
        get_parallel().override(
            tp_rank=0,
            pp_rank=0,
            moe_dp_rank=0,
            moe_ep_rank=0,
            moe_dp_group=SimpleNamespace(world_size=1),
        ),
    ):
        yield


class _DummyVLM(nn.Module):
    vision_weight_prefixes = ("vision_tower.", "mm_projector.")
    use_data_parallel = True

    def __init__(self) -> None:
        super().__init__()
        self.language_model = nn.Linear(4, 4, bias=False)
        self.warmup_called = False

    def vision_warmup_items(self, *, num_images: int):
        self.warmup_called = True
        return [object()] * num_images

    def get_image_feature(self, items):
        self.warmup_called = True
        return torch.zeros(len(items), 4)


class TestDisableMultimodalSkipVisionTower(CustomTestCase):
    def test_unpublished_context_defaults_to_not_skipped(self):
        reset_context()
        self.assertFalse(is_multimodal_disabled())
        self.assertFalse(should_skip_vision_tower(SimpleNamespace()))

    def test_should_skip_vision_tower_honors_disable_multimodal(self):
        cfg = SimpleNamespace(encoder_only=False, language_model_only=False)
        with _runtime_ctx():
            self.assertFalse(is_multimodal_disabled())
            self.assertFalse(should_skip_vision_tower(cfg))

        with _runtime_ctx(disable_multimodal=True):
            self.assertTrue(is_multimodal_disabled())
            self.assertTrue(should_skip_vision_tower(cfg))
            self.assertFalse(multimodal_encoder_runs_here())

        with _runtime_ctx(enable_multimodal=False):
            self.assertTrue(is_multimodal_disabled())
            self.assertTrue(should_skip_vision_tower(cfg))

        encoder_cfg = SimpleNamespace(encoder_only=True, language_model_only=False)
        with _runtime_ctx(disable_multimodal=True):
            self.assertFalse(should_skip_vision_tower(encoder_cfg))

    def test_loader_skipped_vision_prefixes_and_warmup_guard(self):
        model = _DummyVLM()
        model_cfg = SimpleNamespace(is_lm_only=False)

        with _runtime_ctx():
            self.assertEqual(
                _skipped_vision_weight_prefixes(model, model_cfg, model.state_dict()),
                (),
            )

        with _runtime_ctx(disable_multimodal=True):
            self.assertEqual(
                _skipped_vision_weight_prefixes(model, model_cfg, model.state_dict()),
                ("vision_tower.", "mm_projector."),
            )
            with_vision_state = {
                **model.state_dict(),
                "vision_tower.patch_embed.weight": torch.zeros(1),
            }
            self.assertEqual(
                _skipped_vision_weight_prefixes(model, model_cfg, with_vision_state),
                (),
            )
            warmup_vision_encoder(model)
            self.assertFalse(model.warmup_called)

    def test_weight_cache_load_spec_records_skip_vision_tower(self):
        hf_cfg = PretrainedConfig()
        hf_cfg.architectures = ["KimiK3ForConditionalGeneration"]
        hf_cfg.vision_config = PretrainedConfig()
        model_cfg = SimpleNamespace(
            hf_config=hf_cfg,
            model_path="m",
            revision=None,
            quantization=None,
            dtype=torch.bfloat16,
            is_draft_model=False,
            is_multimodal=False,
        )
        text_only_hf_cfg = PretrainedConfig()
        text_only_hf_cfg.architectures = ["SomeDualTextOrVLModel"]
        text_only_cfg = SimpleNamespace(
            **{**model_cfg.__dict__, "hf_config": text_only_hf_cfg}
        )
        with mock.patch(
            "sglang.srt.weight_cache.config._resolve_model_cls",
            return_value=_DummyVLM,
        ):
            with _runtime_ctx():
                full_spec = build_load_spec(
                    SimpleNamespace(**{**model_cfg.__dict__, "is_multimodal": True}),
                    checkpoint_id="rev1",
                    device=torch.device("cpu"),
                )
            with _runtime_ctx(disable_multimodal=True):
                disabled_spec = build_load_spec(
                    model_cfg,
                    checkpoint_id="rev1",
                    device=torch.device("cpu"),
                )
                text_only_spec = build_load_spec(
                    text_only_cfg,
                    checkpoint_id="rev1",
                    device=torch.device("cpu"),
                )
        self.assertFalse(full_spec.skip_vision_tower)
        self.assertTrue(disabled_spec.skip_vision_tower)
        self.assertNotEqual(
            full_spec.digest(include_rank=False),
            disabled_spec.digest(include_rank=False),
        )
        self.assertFalse(text_only_spec.skip_vision_tower)

    def test_require_vision_tower_mentions_disable_multimodal(self):
        with self.assertRaisesRegex(RuntimeError, "--disable-multimodal"):
            require_vision_tower(None, "KimiK3ForConditionalGeneration")


if __name__ == "__main__":
    unittest.main()
