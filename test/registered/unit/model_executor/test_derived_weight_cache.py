"""Online updates must reject model-owned derived buffers before writing."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
    _unsupported_derived_weight_cache_error,
)
from sglang.srt.models import sdar
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _make_updater(model):
    return WeightUpdater(
        tp_rank=0,
        device="cpu",
        gpu_id=0,
        model_config=None,
        custom_weight_loaders={},
        get_model=lambda: model,
        update_model_fields=lambda *args, **kwargs: None,
        recapture_cuda_graph=lambda: None,
        get_model_runner=lambda: None,
    )


class TestDerivedWeightCache(CustomTestCase):
    def _sdar_model(self, refresh_pair):
        parallel = SimpleNamespace(
            pp_group=SimpleNamespace(world_size=1, is_last_rank=True), tp_size=1
        )
        with (
            patch.object(
                sdar.envs.SGLANG_SDAR_REFRESH_PAIR, "get", return_value=refresh_pair
            ),
            patch.object(sdar, "get_parallel", return_value=parallel),
            patch.object(sdar, "get_stream", return_value=None),
            patch.object(sdar, "SDARModel", return_value=nn.Identity()) as backbone,
            patch.object(sdar, "LogitsProcessor"),
        ):
            backbone.return_value.embed_tokens = nn.Identity()
            return sdar.SDARForCausalLM(SimpleNamespace(tie_word_embeddings=True))

    @patch(
        "sglang.srt.weight_cache.utils.get_model",
        new=lambda: SimpleNamespace(weight_cache_mode="off"),
    )
    def test_sdar_refresh_pair_rejects_all_weight_update_entries(self):
        model = self._sdar_model(refresh_pair=True)
        model.load_weights = Mock()
        updater = _make_updater(model)
        for method, args in (
            ("update_weights_from_tensor", ([], "direct")),
            ("load_weights_from_distributed", ([],)),
            ("update_weights_from_disk", ("unused", "auto")),
            ("update_weights_from_ipc", (SimpleNamespace(),)),
        ):
            with self.subTest(method=method):
                success, message = getattr(updater, method)(*args)
                self.assertFalse(success)
                self.assertIn("SDAR refresh sharing", message)
        model.load_weights.assert_not_called()

    def test_sdar_without_refresh_pair_keeps_weight_updates_enabled(self):
        model = self._sdar_model(refresh_pair=False)
        with patch(
            "sglang.kernels.ops.gemm.bf16_fp32.hpc_bf16xfp32_gemm_enabled",
            return_value=False,
        ):
            self.assertIsNone(_unsupported_derived_weight_cache_error(model))

    def test_nested_model_cache_rejects_updates(self):
        model = torch.nn.Sequential(
            torch.nn.Linear(2, 2, bias=False, device="cpu"),
            torch.nn.Sequential(torch.nn.Module()),
        )
        model[1][0]._derived_weight_cache_error = "derived scales require restart"
        original = model[0].weight.detach().clone()
        updater = _make_updater(model)
        with patch(
            "sglang.srt.weight_cache.utils.get_model",
            return_value=SimpleNamespace(weight_cache_mode="off"),
        ):
            self.assertEqual(
                updater.update_weights_from_tensor(
                    [("0.weight", torch.zeros_like(original))], load_format="direct"
                ),
                (False, "derived scales require restart"),
            )
        self.assertTrue(torch.equal(model[0].weight, original))

    def test_dspine_direct_update_rejects_before_writing_weights(self):
        from sglang.srt.models.dspine import DSpineDraftModel

        model = nn.Linear(2, 2, bias=False, device="cpu")
        model._direct_weight_update_error = DSpineDraftModel._direct_weight_update_error
        previous = model.weight.detach().clone()
        updater = _make_updater(model)
        success, reason = updater.update_weights_from_tensor(
            [("weight", torch.zeros_like(previous))],
            load_format="direct",
        )
        self.assertFalse(success)
        self.assertIn("DSPINE direct weight updates", reason)
        torch.testing.assert_close(model.weight, previous, atol=0, rtol=0)


class TestNativeDSparkWeightCompatibility(CustomTestCase):
    @staticmethod
    def native_class():
        from sglang.srt.models.ling_v3_dspark import LingV3ForCausalLMDSparkMLA

        return LingV3ForCausalLMDSparkMLA

    def test_attached_native_reload_rejects_before_any_parameter_write(self):
        cls = self.native_class()
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.config = SimpleNamespace(q_lora_rank=None, num_experts=1)
        model.is_bundled = False
        model.confidence_head = None
        model.target_proj = nn.Linear(2, 2, bias=False)
        model.target_proj.weight.data.fill_(1)
        model.attach_shared_modules(
            embed_tokens=nn.Embedding(3, 2), lm_head=nn.Linear(2, 3, bias=False)
        )
        target = nn.Module()
        target.embed_tokens, target.lm_head = model.embed_tokens, model.lm_head
        self.assertEqual(
            _unsupported_derived_weight_cache_error(target),
            model._derived_weight_cache_error,
        )
        before = {
            name: value.detach().clone() for name, value in model.named_parameters()
        }
        with self.assertRaisesRegex(ValueError, "restart|Restart"):
            model.load_weights([("target_proj.weight", torch.zeros(2, 2))])
        for name, value in model.named_parameters():
            torch.testing.assert_close(value, before[name])


if __name__ == "__main__":
    unittest.main()
