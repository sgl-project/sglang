"""The DeepSeek-V4.1 XPU optimizations turn on for that model on XPU only, and
the sgl-kernel-xpu switches they set do not outlive the engine that set them.

DeepSeek-V4.1 prefill CP: on XPU it keeps the decoder bounded replay and runs
the CP-aware sparse prefill; a checkpoint with a vision tower serves text only."""

import unittest
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

from sglang.srt.arg_groups.deepseek_v4_hook import (
    _xpu_interleave_cp_replays_tail,
    validate_deepseek_v4_cp,
)
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.xpu import dsv41_xpu
from sglang.srt.layers.attention import deepseek_v4_backend as backend
from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
from sglang.srt.layers.moe.utils import shared_expert_tp1_enabled
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, override_platform, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=15, suite="extra-test-1-gpu-xpu")

V41 = SimpleNamespace(model_type="deepseek_v41")
OTHER = SimpleNamespace(model_type="qwen3_moe")
V4 = SimpleNamespace(model_type="deepseek_v4")


def _mxfp4_act_input() -> bool:
    from sgl_kernel import fused_experts_features

    return fused_experts_features().mxfp4_act_input


def _triton_combine_on() -> bool:
    from sgl_kernel import moe_combine_triton

    return moe_combine_triton.use_triton_combine()


@unittest.skipUnless(is_xpu(), "XPU required")
class TestDsv41XpuGate(CustomTestCase):
    def setUp(self):
        state = get_context().flags.xpu.override(
            dsv41=False,
            dsv41_prefill_cp=False,
            dsv41_moe_mxfp4_input=False,
            dsv41_kernel_switches_on=False,
        )
        state.__enter__()
        self.addCleanup(state.__exit__, None, None, None)
        # Runs before the flags are restored: the kernel switches go back off.
        self.addCleanup(dsv41_xpu.turn_off_kernel_switches)

    def test_other_model_or_platform_stays_off(self):
        for hf_config, xpu in ((OTHER, True), (V41, False)):
            with patch.object(dsv41_xpu, "is_xpu", return_value=xpu):
                dsv41_xpu.configure(hf_config=hf_config, enable_prefill_cp=True)
            self.assertFalse(dsv41_xpu.enabled())
            self.assertFalse(dsv41_xpu.cp_enabled())
            self.assertFalse(dsv41_xpu.mxfp8_prepacked_linear_enabled())
            self.assertFalse(dsv41_xpu.indexer_tp_shard_enabled())
            self.assertFalse(dsv41_xpu.fp8_direct_prefill_enabled())
            self.assertFalse(_triton_combine_on())

    def test_dsv41_xpu_defaults(self):
        dsv41_xpu.configure(hf_config=V41, enable_prefill_cp=False)
        self.assertTrue(dsv41_xpu.enabled())
        self.assertFalse(dsv41_xpu.cp_enabled())
        self.assertTrue(dsv41_xpu.mxfp8_prepacked_linear_enabled())
        self.assertTrue(dsv41_xpu.indexer_tp_shard_enabled())
        self.assertTrue(dsv41_xpu.fp8_direct_prefill_enabled())
        self.assertFalse(dsv41_xpu.cp_fp8_comm_enabled())

    def test_dsv41_xpu_cp(self):
        dsv41_xpu.configure(hf_config=V41, enable_prefill_cp=True)
        self.assertTrue(dsv41_xpu.cp_enabled())
        self.assertTrue(dsv41_xpu.cp_fp8_comm_enabled())
        # Under CP the workspace holds MXFP8 rows for the same kernel.
        self.assertTrue(dsv41_xpu.fp8_direct_prefill_enabled())

    def test_explicit_indexer_setting_wins(self):
        dsv41_xpu.configure(hf_config=V41, enable_prefill_cp=False)
        with envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD.override(False):
            self.assertFalse(dsv41_xpu.indexer_tp_shard_enabled())
        dsv41_xpu.configure(hf_config=OTHER, enable_prefill_cp=False)
        with envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD.override(True):
            self.assertTrue(dsv41_xpu.indexer_tp_shard_enabled())

    def test_moe_switches_need_mxfp4_act_input(self):
        """With an sgl-kernel-xpu whose fused_experts takes no MXFP4 activations,
        the combine never writes the CP FP8 target; the MoE switches and the CP
        MXFP4 gather must stay off, or the reduce-scatter sums zero blocks."""
        import sgl_kernel

        with patch.object(
            sgl_kernel,
            "fused_experts_features",
            return_value=SimpleNamespace(mxfp4_act_input=False),
        ):
            dsv41_xpu.configure(hf_config=V41, enable_prefill_cp=True)
        self.assertTrue(dsv41_xpu.cp_enabled())
        self.assertFalse(dsv41_xpu.moe_mxfp4_input_enabled())
        self.assertFalse(_triton_combine_on())

    def test_next_engine_resets_kernel_switches(self):
        """A process that builds DSv4.1 + CP, then another DSv4 model, must not
        keep the DSv4.1 kernel paths."""
        if not _mxfp4_act_input():
            self.skipTest("this sgl-kernel-xpu never turns the MoE switches on")
        dsv41_xpu.configure(hf_config=V41, enable_prefill_cp=True)
        self.assertTrue(dsv41_xpu.moe_mxfp4_input_enabled())
        self.assertTrue(_triton_combine_on())
        dsv41_xpu.configure(hf_config=V4, enable_prefill_cp=False)
        self.assertFalse(
            dsv41_xpu.enabled()
            or dsv41_xpu.cp_enabled()
            or dsv41_xpu.moe_mxfp4_input_enabled()
            or _triton_combine_on()
        )

    def test_reset_context_clears_state_and_kernel_switches(self):
        """reset_context() leaves no DSv4.1 XPU path on, including the replicated
        shared expert and the sgl-kernel-xpu switches; an explicit env still wins."""
        with envs.SGLANG_SHARED_EXPERT_TP1.override(None):
            envs.SGLANG_SHARED_EXPERT_TP1.clear()
            dsv41_xpu.configure(hf_config=V41, enable_prefill_cp=True)
            self.assertTrue(shared_expert_tp1_enabled())
            with envs.SGLANG_SHARED_EXPERT_TP1.override(False):
                self.assertFalse(shared_expert_tp1_enabled())
            switches_were_on = _triton_combine_on()
            reset_context()
            self.assertFalse(
                dsv41_xpu.enabled()
                or dsv41_xpu.cp_enabled()
                or dsv41_xpu.moe_mxfp4_input_enabled()
                or shared_expert_tp1_enabled()
                or _triton_combine_on()
            )
        self.assertEqual(switches_were_on, _mxfp4_act_input())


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
