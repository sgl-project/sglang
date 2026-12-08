"""SGLANG_OPT_USE_MULTI_STREAM_OVERLAP gates DeepseekV4 Engram side stream. CPU only."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_v4
from sglang.srt.models import deepseek_v4_boundary as boundary
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestDeepseekV4EngramOverlap(CustomTestCase):
    def _build_model_with_overlap(self, overlap: bool, *, npu: bool = False):
        config = SimpleNamespace(
            vocab_size=32,
            hidden_size=8,
            rms_norm_eps=1e-6,
            hc_eps=1e-5,
            hc_mult=2,
            hc_pre_from_prev_sublayer=npu,
            num_hidden_layers=1,
            model_type="deepseek_v41",
            vision_n_layers=0,
            language_model_only=True,
        )
        parallel = SimpleNamespace(
            pp_group=SimpleNamespace(is_first_rank=False, is_last_rank=True),
            attn_dp_size=1,
        )
        exec_ctx = SimpleNamespace(
            features=SimpleNamespace(enable_decoder_swa_bounded_replay=False)
        )
        fake_stream = object()
        device_module = SimpleNamespace(Stream=Mock(return_value=fake_stream))
        with (
            patch.object(deepseek_v4, "_is_cuda", not npu),
            patch.object(deepseek_v4, "_is_hip", False),
            patch.object(deepseek_v4, "_is_npu", npu),
            patch.object(deepseek_v4, "_is_xpu", False),
            patch.object(deepseek_v4, "get_parallel", return_value=parallel),
            patch.object(deepseek_v4, "get_exec", return_value=exec_ctx),
            patch.object(deepseek_v4, "is_dp_attention_enabled", return_value=False),
            patch.object(deepseek_v4, "PPMissingLayer", torch.nn.Identity),
            patch.object(deepseek_v4, "RMSNorm", torch.nn.Identity),
            patch.object(deepseek_v4, "make_pp_layers", return_value=([], 0, 0)),
            patch.object(
                deepseek_v4,
                "make_hc_head_params",
                return_value=(None, None, None),
            ),
            patch.object(
                deepseek_v4.EngramLayout,
                "from_config",
                return_value=object(),
            ),
            patch.object(
                deepseek_v4.EngramHasher,
                "from_config",
                return_value=object(),
            ),
            patch.object(
                deepseek_v4.DecoderReplayTail,
                "maybe_create",
                return_value=None,
            ),
            patch.object(
                deepseek_v4.torch,
                "get_device_module",
                return_value=device_module,
            ),
            patch.object(
                deepseek_v4.envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP,
                "get",
                return_value=overlap,
            ),
        ):
            model = deepseek_v4.DeepseekV4Model(config)
        return model, fake_stream

    def test_engram_kv_stream_honors_multi_stream_overlap_env(self):
        disabled, _ = self._build_model_with_overlap(False)
        self.assertIsNone(disabled.engram_kv_stream)

        enabled, fake_stream = self._build_model_with_overlap(True)
        self.assertIs(enabled.engram_kv_stream, fake_stream)

    def test_npu_host_prefetch_defaults_on_and_can_be_disabled(self):
        from sglang.srt.hardware_backend.npu.modules.engram_offload import (
            NpuEngramPrefetch,
        )

        prefetch = object()
        with patch.object(
            NpuEngramPrefetch, "maybe_create", return_value=prefetch
        ) as create:
            # Empty bool values resolve to the default, independently of the
            # CUDA-only multi-stream switch used by the fixture.
            with deepseek_v4.envs.SGLANG_OPT_NPU_ENGRAM_OFFLOAD_OVERLAP.override(""):
                enabled, _ = self._build_model_with_overlap(False, npu=True)
            self.assertIs(enabled.engram_offload_prefetch, prefetch)
            create.assert_called_once()
            create.reset_mock()
            with deepseek_v4.envs.SGLANG_OPT_NPU_ENGRAM_OFFLOAD_OVERLAP.override(False):
                disabled, _ = self._build_model_with_overlap(False, npu=True)
            self.assertIsNone(disabled.engram_offload_prefetch)
            create.assert_not_called()

    def test_decode_and_verify_fallback_vs_hoisted_engram_path(self):
        class EngramStub(torch.nn.Module):
            layer_hash_index = 0

            def __init__(self):
                super().__init__()
                self.embed_rows = Mock(
                    side_effect=lambda h, fb, cp: h.unsqueeze(-1).float() + 1.0
                )
                self.project = Mock(side_effect=lambda emb: emb * 2.0)
                self.gate = Mock(
                    side_effect=lambda residual, kv, **kw: residual + kv.unsqueeze(1)
                )
                self.forward_calls = 0

            def forward(self, residual, hashes, forward_batch, **kwargs):
                self.forward_calls += 1
                kv = self.project(self.embed_rows(hashes, forward_batch, False))
                return self.gate(residual, kv, **kwargs)

        class LayerStub(torch.nn.Module):
            boundary_mhc_fusions = False
            boundary_pre_from_prev = True
            hc_cfg = mhc.HcConfig(2, 4, 1e-5, 1e-6, 4, True, False)

            def __init__(self, engram):
                super().__init__()
                self.engram = engram

            def forward(self, hidden_states, forward_batch, **kwargs):
                stream = residual_batch.stream_of(forward_batch)
                stream.check(hidden_states)
                update = boundary.HcUpdate(self, False)
                update.post = lambda value, state, **kw: mhc.HcState(
                    state.residual + value, torch.ones(2, 2)
                )
                return stream.record(hidden_states.residual + 1.0, update)

        def run_forward(mode, use_side_stream, *, use_offload_prefetch=False):
            engram = EngramStub()
            model = deepseek_v4.DeepseekV4Model.__new__(deepseek_v4.DeepseekV4Model)
            torch.nn.Module.__init__(model)
            model.layers = torch.nn.ModuleList([LayerStub(engram)])
            model.start_layer, model.end_layer = 0, 1
            model.pp_group = SimpleNamespace(world_size=1)
            model.late_layer_start = None
            model.dspark_layers_to_capture = []
            model.engram_hasher = Mock(return_value=torch.tensor([[3], [5]]))
            kv_ready = object()
            current_stream = SimpleNamespace(wait_event=Mock())
            side_stream = SimpleNamespace(
                wait_stream=Mock(), record_event=Mock(return_value=kv_ready)
            )
            model.engram_kv_stream = side_stream if use_side_stream else None
            if use_offload_prefetch:
                model.engram_offload_prefetch = SimpleNamespace(
                    prefetch=Mock(
                        return_value={
                            0: SimpleNamespace(
                                wait=Mock(return_value=torch.tensor([[4.0], [6.0]]))
                            )
                        }
                    )
                )
            positions = torch.arange(2)
            batch = SimpleNamespace(
                positions=positions,
                input_ids=positions,
                forward_mode=mode,
                residual_stream=None,
            )
            source = torch.zeros(2, 2, 4)
            parallel = SimpleNamespace(attn_dp_size=8 if use_offload_prefetch else 1)
            recorder = SimpleNamespace(with_current_layer=lambda _: nullcontext())
            with (
                patch.object(deepseek_v4, "_is_cuda", True),
                patch.object(deepseek_v4, "_is_hip", False),
                patch.object(deepseek_v4, "_is_npu", False),
                patch.object(deepseek_v4, "get_parallel", return_value=parallel),
                patch.object(deepseek_v4, "is_cp_active", return_value=False),
                patch.object(
                    deepseek_v4, "check_cuda_graph_backend", return_value=False
                ),
                patch.object(
                    deepseek_v4,
                    "get_global_expert_distribution_recorder",
                    return_value=recorder,
                ),
                patch.object(
                    deepseek_v4.torch.cuda,
                    "current_stream",
                    return_value=current_stream,
                ),
                patch.object(
                    deepseek_v4.torch.cuda,
                    "stream",
                    side_effect=lambda s: nullcontext(),
                ),
            ):
                output, pre, tail = model._forward_layers_hc_pre_from_prev(
                    positions, source, batch, positions, positions, False, None
                )
            engram.main_hash_calls = model.engram_hasher.call_count
            return output, pre, tail, engram, current_stream, side_stream, kv_ready

        for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
            with self.subTest(mode=mode):
                off = run_forward(mode, use_side_stream=False)
                out_off, _, _, engram_off, cur_off, side_off, _ = off
                self.assertEqual(engram_off.forward_calls, 1)
                side_off.wait_stream.assert_not_called()
                cur_off.wait_event.assert_not_called()

                on = run_forward(mode, use_side_stream=True)
                out_on, _, _, engram_on, cur_on, side_on, kv_ready = on
                self.assertEqual(engram_on.forward_calls, 0)
                engram_on.embed_rows.assert_called_once()
                engram_on.project.assert_called_once()
                engram_on.gate.assert_called_once()
                side_on.wait_stream.assert_called_once_with(cur_on)
                cur_on.wait_event.assert_called_once_with(kv_ready)
                torch.testing.assert_close(out_off, out_on)

        # The NPU prefetch helper has already hashed and fetched the rows. Check
        # the model consumer branch without importing a device runtime: it must
        # not commit history a second time or issue a collective lookup at DP8.
        for mode in (ForwardMode.DECODE, ForwardMode.EXTEND, ForwardMode.MIXED):
            with self.subTest(prefetch_mode=mode):
                off = run_forward(mode, use_side_stream=False)
                prefetched = run_forward(
                    mode, use_side_stream=False, use_offload_prefetch=True
                )
                torch.testing.assert_close(prefetched[0], off[0])
                self.assertEqual(prefetched[3].main_hash_calls, 0)
                self.assertEqual(off[3].main_hash_calls, 1)
                self.assertEqual(prefetched[3].forward_calls, 0)
                prefetched[3].embed_rows.assert_not_called()
                prefetched[3].project.assert_called_once()
                prefetched[3].gate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
