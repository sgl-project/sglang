"""Online updates must reject model-owned derived buffers before writing."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from torch import nn

from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
    _unsupported_derived_weight_cache_error,
)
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


def _updater(model):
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


class TestWeightCacheSessionGuard(unittest.TestCase):
    """begin/end mutate param.data in place (restore/repack), so a session
    must not open or finalize while the CUDA IPC weight cache is active:
    the weights are the daemon's master copy shared with co-attached
    engines. P2P/RDMA sessions never reach a load endpoint, so the guard
    has to live on begin/end themselves."""

    def _run_session(self, mode):
        model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False, device="cpu"))
        updater = _updater(model)
        module = "sglang.srt.model_executor.model_runner_components.weight_updater"
        with (
            patch(
                f"{module}.get_model",
                return_value=SimpleNamespace(weight_cache_mode=mode),
            ),
            patch(f"{module}.DefaultModelLoader") as loader,
            patch(f"{module}.post_load_weights") as post_load,
        ):
            loader.restore_weights_before_loading = MagicMock()
            loader.postprocess_weights = MagicMock()
            begin_error = end_error = None
            try:
                updater.begin_weight_update()
            except RuntimeError as e:
                begin_error = str(e)
            try:
                updater.end_weight_update(run_post_load=True)
            except RuntimeError as e:
                end_error = str(e)
        return begin_error, end_error, loader, post_load

    def test_begin_and_end_rejected_while_weight_cache_active(self):
        for mode in ("client", "daemon"):
            with self.subTest(mode=mode):
                begin_error, end_error, loader, post_load = self._run_session(mode)
                self.assertIn("begin_weight_update is not supported", begin_error)
                self.assertIn("end_weight_update is not supported", end_error)
                loader.restore_weights_before_loading.assert_not_called()
                loader.postprocess_weights.assert_not_called()
                post_load.assert_not_called()

    def test_begin_and_end_proceed_when_weight_cache_off(self):
        begin_error, end_error, loader, post_load = self._run_session("off")
        self.assertIsNone(begin_error)
        self.assertIsNone(end_error)
        loader.restore_weights_before_loading.assert_called_once()
        loader.postprocess_weights.assert_called_once()
        post_load.assert_called_once()


if __name__ == "__main__":
    unittest.main()
