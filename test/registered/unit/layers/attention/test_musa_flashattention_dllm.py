import importlib.machinery
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _stub_module(name):
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None)
    module.__path__ = []
    module.__getattr__ = lambda _: MagicMock()
    return module


with patch.dict(
    sys.modules,
    {
        "sgl_kernel": _stub_module("sgl_kernel"),
        "torch_musa": _stub_module("torch_musa"),
        "sgl_kernel.flash_attn": _stub_module("sgl_kernel.flash_attn"),
        "flash_attn_interface": _stub_module("flash_attn_interface"),
    },
):
    from sglang.srt.hardware_backend.musa.attention import (
        flashattention_backend as fa_backend,
    )
    from sglang.srt.layers.attention import flashattention_backend as parent_backend
    from sglang.srt.model_executor.forward_mode import ForwardMode


class TestMusaFlashAttentionDllm(unittest.TestCase):
    @staticmethod
    def _forward_batch(
        *,
        batch_size=1,
        has_prefix=False,
        decode=False,
        target_verify=False,
        draft_extend=False,
        spec_info=None,
        context_parallel_extend=False,
    ):
        forward_mode = Mock()
        forward_mode.is_decode_or_idle.return_value = decode
        forward_mode.is_target_verify.return_value = target_verify
        forward_mode.is_draft_extend_v2.return_value = draft_extend
        forward_mode.is_extend_or_draft_extend_or_mixed.return_value = has_prefix
        forward_mode.is_context_parallel_extend.return_value = context_parallel_extend
        return SimpleNamespace(
            batch_size=batch_size,
            extend_prefix_lens_cpu=[1] if has_prefix else [0],
            forward_mode=forward_mode,
            spec_info=spec_info,
        )

    @staticmethod
    def _backend():
        backend = object.__new__(fa_backend.MusaFlashAttentionBackend)
        backend.num_splits = 1
        backend.topk = 1
        backend.page_size = 1
        backend.runner_ids = MagicMock()
        backend._get_scheduler_metadata = None
        backend.kv_cache_dtype = MagicMock()
        backend.has_softcap = False
        backend._attention_layouts = fa_backend.MusaAttentionLayouts(
            full=(8, 2, 64, 64),
            sliding_window=None,
            sliding_window_size=None,
            has_full_attention=True,
            has_local_attention=False,
            has_cross_attention=False,
            has_sliding_window_local_attention=False,
        )
        backend._mla_attention_layout = None
        backend.forward_metadata = None
        backend.forward_metadata_spec_decode_expand = None
        backend._captured_graph_metadata = {}
        return backend

    def test_dllm_paged_attention_uses_the_planned_left_padding(self):
        backend = self._backend()
        backend.use_mla = backend.has_swa = backend.has_local_attention = False
        backend.use_sliding_window_kv_pool = backend.fa_skip_kv_cache = False
        backend.is_prefill_aware_swa = False
        backend.runner_ids.is_translating = False
        backend.local_attn_builder = None
        backend.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(4, dtype=torch.int32).view(1, 4)
        )
        backend.kv_cache_dtype_str = "auto"
        backend.token_to_kv_pool = Mock()
        backend.token_to_kv_pool.get_kv_buffer.return_value = torch.zeros(2, 4, 2, 64)
        batch = self._forward_batch()
        batch.forward_mode = ForwardMode.DLLM_EXTEND
        batch.mha_return_lse = False
        batch.encoder_lens = None
        batch.attn_cp_metadata = None
        batch.req_pool_indices = torch.tensor([0])
        batch.extend_seq_lens_cpu = [4]
        batch.positions = torch.arange(4)
        batch.seq_lens_sum = 4
        batch.seq_lens = batch.seq_lens_cpu = torch.tensor([4], dtype=torch.int32)
        pads = torch.tensor([1], dtype=torch.int32)
        layer = fa_backend.RadixAttention(8, 64, 0.125, 2, 0)
        q = torch.arange(4 * 8 * 64, dtype=torch.float32).view(4, 8, 64)
        lse = torch.arange(32, dtype=torch.float32).view(8, 4)
        backend.flash_attn_varlen_func = Mock()
        backend.flash_attn_with_kvcache = fa_backend.flash_attn_with_kvcache
        with (
            patch.object(parent_backend, "is_cp_sharded_padded", return_value=False),
            patch.object(
                fa_backend,
                "mate_flash_attn_with_kvcache",
                return_value=(q, lse, None, None),
            ) as kernel,
            patch.object(fa_backend, "get_scheduler_metadata") as plan,
            patch.object(fa_backend, "get_exec") as execution,
        ):
            execution.return_value.deterministic.enable_deterministic_inference = True
            backend.init_forward_metadata(batch, cache_leftpad=pads)
            output, actual_lse = backend.forward_extend(
                q, None, None, layer, batch, return_lse=True
            )
            call = kernel.call_args.kwargs
            planned = plan.call_args.kwargs
            execution.return_value.deterministic.enable_deterministic_inference = False
            batch.forward_mode = ForwardMode.EXTEND
            batch.extend_prefix_lens_cpu = [1]
            batch.extend_seq_lens_cpu = [3]
            batch.extend_seq_lens = torch.tensor([3])
            backend.init_forward_metadata(batch)
            kernel.return_value = q[:3]
            result = backend.forward_extend(
                q[:3], None, None, layer, batch, return_lse=True
            )
            self.assertTrue(torch.equal(result, q[:3].flatten(1)))
            self.assertIsNone(kernel.call_args.kwargs["cache_leftpad"])
            self.assertFalse(kernel.call_args.kwargs["return_softmax_lse"])
            self.assertTrue(kernel.call_args.kwargs["causal"])
        self.assertIs(call["scheduler_metadata"], plan.return_value)
        for args in (planned, call):
            self.assertIs(args["cache_leftpad"], pads)
            self.assertEqual(args["cache_seqlens"].tolist(), [4])
            self.assertIsNone(args["cu_seqlens_k_new"])
            self.assertFalse(args["causal"])
        self.assertTrue(call["return_softmax_lse"])
        self.assertTrue(torch.equal(output, q.flatten(1)))
        self.assertTrue(torch.equal(actual_lse, lse.T))

    def test_dllm_graph_leftpad_matches_captured_batch(self):
        backend = self._backend()
        backend.forward_metadata = fa_backend.MusaFlashAttentionMetadata()
        backend.decode_cuda_graph_metadata = {}
        batch = self._forward_batch(batch_size=2)
        batch.forward_mode = ForwardMode.DLLM_EXTEND
        batch.positions = torch.arange(8)
        batch.seq_lens_sum = 8
        pads = torch.zeros(2, dtype=torch.int32)
        with (
            patch.object(
                parent_backend.FlashAttentionBackend, "init_forward_metadata_out_graph"
            ),
            patch.object(backend, "_prepare_graph_capture_scheduler_metadata"),
            patch.object(backend, "_prepare_graph_replay_scheduler_metadata"),
            patch.object(fa_backend, "get_exec") as execution,
        ):
            execution.return_value.deterministic.enable_deterministic_inference = True
            init = backend.init_forward_metadata_out_graph
            init(batch, in_capture=True, cache_leftpad=pads)
            for invalid in (
                torch.tensor([3], dtype=torch.int32),
                torch.tensor([1.5, 0.9]),
                None,
            ):
                with (
                    self.subTest(invalid=invalid),
                    self.assertRaisesRegex(ValueError, "cache_leftpad"),
                ):
                    init(batch, cache_leftpad=invalid)
                self.assertEqual(pads.tolist(), [0, 0])
            init(batch, cache_leftpad=torch.tensor([3, 0], dtype=torch.int32))
            self.assertIs(backend.forward_metadata.cache_leftpad, pads)
            self.assertEqual(pads.tolist(), [3, 0])

    def test_dllm_deterministic_rejects_cached_or_unknown_prefix(self):
        backend = self._backend()
        batch = self._forward_batch(batch_size=2)
        batch.forward_mode = ForwardMode.DLLM_EXTEND
        batch.positions = torch.arange(8)
        with (
            patch.object(parent_backend.FlashAttentionBackend, "init_forward_metadata"),
            patch.object(
                parent_backend.FlashAttentionBackend, "init_forward_metadata_out_graph"
            ),
            patch.object(fa_backend, "get_exec") as execution,
        ):
            execution.return_value.deterministic.enable_deterministic_inference = True
            for total in (12, None):
                batch.seq_lens_sum = total
                for init in (
                    backend.init_forward_metadata,
                    backend.init_forward_metadata_out_graph,
                ):
                    with self.subTest(total=total, init=init):
                        with self.assertRaisesRegex(
                            NotImplementedError, "deterministic"
                        ):
                            init(batch)


if __name__ == "__main__":
    unittest.main()
