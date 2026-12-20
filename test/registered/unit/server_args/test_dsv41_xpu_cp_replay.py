"""DeepSeek-V4.1 prefill CP: on XPU it keeps the decoder bounded replay and runs
the CP-aware sparse prefill; a checkpoint with a vision tower serves text only."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.arg_groups.deepseek_v4_hook import (
    _xpu_interleave_cp_replays_tail,
    validate_deepseek_v4_cp,
)
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.layers.attention import deepseek_v4_backend as backend
from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _cfg(**overrides):
    cfg = dict(enable_prefill_cp=True, cp_strategy="interleave", dcp_size=1)
    cfg.update(overrides)
    return SimpleNamespace(**cfg)


class TestXpuCpDecoderReplay(CustomTestCase):
    @override_platform(is_xpu=True)
    def test_xpu_interleave_cp_keeps_decoder_replay(self):
        self.assertTrue(_xpu_interleave_cp_replays_tail(_cfg()))

    @override_platform(is_xpu=True)
    def test_xpu_other_cp_layouts_drop_decoder_replay(self):
        for overrides in (
            dict(cp_strategy="zigzag"),
            dict(dcp_size=2),
            dict(enable_prefill_cp=False),
        ):
            with self.subTest(**overrides):
                self.assertFalse(_xpu_interleave_cp_replays_tail(_cfg(**overrides)))

    @override_platform(is_xpu=False)
    def test_other_platforms_unchanged(self):
        self.assertFalse(_xpu_interleave_cp_replays_tail(_cfg()))


def _backend_self():
    return SimpleNamespace(
        is_dsv41=True,
        mega_attn=False,
        trtllm_attn=False,
        dsv4_prefill_backend=None,
        token_to_kv_pool=SimpleNamespace(request_window=None),
        forward_metadata=SimpleNamespace(late_layer_tail=None),
    )


def _cp_batch(local_index=None):
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        attn_cp_metadata=InterleaveContextParallelMetadata(local_index=local_index),
    )


class TestXpuCpSparsePrefill(CustomTestCase):
    def _use_sparse(self, self_obj, batch, *, is_xpu):
        with (
            mock.patch.object(backend, "_is_xpu", is_xpu),
            mock.patch.object(backend, "is_cp_active", return_value=True),
            mock.patch.object(
                backend, "use_dsv4_q8kv8_sparse_prefill", return_value=False
            ),
            override_platform(is_sm90=False, is_sm120=False),
        ):
            return backend.DeepseekV4AttnBackend._use_sparse_prefill(
                self_obj, batch, num_qo_tokens=8
            )

    def test_xpu_cp_uses_sparse_prefill(self):
        self.assertTrue(self._use_sparse(_backend_self(), _cp_batch(), is_xpu=True))

    def test_non_sm90_cuda_cp_stays_paged(self):
        self.assertFalse(self._use_sparse(_backend_self(), _cp_batch(), is_xpu=False))

    def test_xpu_cp_decoder_tail_stays_paged(self):
        self_obj = _backend_self()
        self_obj.forward_metadata = SimpleNamespace(late_layer_tail=object())
        self.assertFalse(self._use_sparse(self_obj, _cp_batch(), is_xpu=True))


def _v41_cp_args(vision_n_layers, **overrides):
    args = ServerArgs(
        **{
            "model_path": "local-deepseek-v41",
            "enable_prefill_cp": True,
            "cp_strategy": "interleave",
            "tp_size": 2,
            "attention_backend": "dsv4",
            # What the MoE arg resolution publishes before this hook runs.
            "moe_a2a_backend": "none",
            **overrides,
        }
    )
    hf_config = SimpleNamespace(
        architectures=["DeepseekV4ForCausalLM"],
        model_type="deepseek_v41",
        vision_n_layers=vision_n_layers,
        language_model_only=False,
    )
    args._model_config = SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=hf_config,
        is_multimodal=vision_n_layers > 0,
    )
    return args


class TestV41CpTextOnly(CustomTestCase):
    @override_platform(is_xpu=True, is_hip=False, is_npu=False, is_musa=False)
    def test_vision_checkpoint_serves_text_only_under_cp(self):
        args = _v41_cp_args(vision_n_layers=27)
        validate_deepseek_v4_cp(args)
        self.assertTrue(resolving_view(args).language_model_only)

    @override_platform(is_xpu=False, is_hip=False, is_npu=False, is_musa=False)
    def test_vision_checkpoint_keeps_the_tower_off_xpu(self):
        """Other platforms build the vision tower under prefill CP
        (DeepseekV4ForCausalLM checks PP and the MoE A2A backend), so the
        XPU text-only fallback must not strip their multimodal serving."""
        args = _v41_cp_args(vision_n_layers=27)
        validate_deepseek_v4_cp(args)
        self.assertFalse(resolving_view(args).language_model_only)

    @override_platform(is_xpu=True, is_hip=False, is_npu=False, is_musa=False)
    def test_text_checkpoint_and_no_cp_are_left_alone(self):
        for args in (
            _v41_cp_args(vision_n_layers=0),
            _v41_cp_args(vision_n_layers=27, enable_prefill_cp=False),
        ):
            with self.subTest(cp=args.enable_prefill_cp):
                validate_deepseek_v4_cp(args)
                self.assertFalse(resolving_view(args).language_model_only)


if __name__ == "__main__":
    unittest.main()
