"""Unit tests for the forward attention paths of AscendAttnBackend."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

# Loaded before the NPU stubs below: importing transformers runs accelerate's
# find_spec("torch_npu") and must see a CPU-only environment.
import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention import ascend_backend as ab  # noqa: E402
from sglang.srt.hardware_backend.npu.attention.ascend_backend import (  # noqa: E402
    AscendAttnBackend,
    ForwardMetadata,
)
from sglang.srt.hardware_backend.npu.dcp_extend_gather import (  # noqa: E402
    NPUDecodeContextParallelMetadata,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402


def _bare(**attrs):
    backend = object.__new__(AscendAttnBackend)
    for key, value in attrs.items():
        setattr(backend, key, value)
    return backend


def _meta(**overrides):
    return ForwardMetadata(**overrides)


class TestForwardSparseDcpGathered(CustomTestCase):
    def _backend(self, **overrides):
        attrs = dict(kv_cache_dtype=torch.bfloat16)
        attrs.update(overrides)
        return _bare(**attrs)

    def _dcp_meta(self):
        return NPUDecodeContextParallelMetadata(
            extend_kv=(torch.zeros(4, 1, 8), torch.zeros(4, 1, 4)),
            dcp_kv_indptr=torch.tensor([0, 4]),
        )

    def test_unsupported_dtype_raises(self):
        backend = self._backend(kv_cache_dtype=torch.float8_e4m3fn)
        with self.assertRaises(NotImplementedError):
            backend._forward_sparse_dcp_gathered(
                torch.zeros(2, 1, 8),
                torch.zeros(2, 1, 4),
                None,
                SimpleNamespace(scaling=0.1),
                torch.tensor([1, 2], dtype=torch.int32),
                self._dcp_meta(),
            )

    def test_bf16_path_pads_topk(self):
        backend = self._backend()
        out = torch.zeros(2, 1, 8)
        with patch.object(
            ab.torch_npu, "npu_sparse_flash_attention", return_value=(out, None, None)
        ) as kernel:
            result = backend._forward_sparse_dcp_gathered(
                torch.zeros(2, 1, 8),
                torch.zeros(2, 1, 4),
                torch.zeros(2, 4, dtype=torch.long),
                SimpleNamespace(scaling=0.1),
                torch.tensor([1, 2], dtype=torch.int32),
                self._dcp_meta(),
            )
        self.assertIs(result, out)
        kernel.assert_called_once()
        _, kwargs = kernel.call_args
        self.assertEqual(kwargs["layout_kv"], "TND")

    def test_no_topk_passes_three_dim_indices(self):
        backend = self._backend()
        out = torch.zeros(2, 1, 8)
        topk_3d = torch.zeros(2, 1, 4, dtype=torch.long)
        with patch.object(
            ab.torch_npu, "npu_sparse_flash_attention", return_value=(out, None, None)
        ) as kernel:
            backend._forward_sparse_dcp_gathered(
                torch.zeros(2, 1, 8),
                torch.zeros(2, 1, 4),
                topk_3d,
                SimpleNamespace(scaling=0.1),
                torch.tensor([1, 2], dtype=torch.int32),
                self._dcp_meta(),
            )
        _, kwargs = kernel.call_args
        self.assertEqual(kwargs["sparse_indices"].shape, (2, 1, 4))


class TestDoCpBalanceAttn(CustomTestCase):
    def _backend(self, store_fp8):
        pool = SimpleNamespace(dsa_kv_cache_store_fp8=store_fp8)
        return _bare(
            token_to_kv_pool=pool,
            forward_metadata=_meta(block_tables=torch.zeros(1, 4, dtype=torch.int32)),
            qk_rope_head_dim=4,
        )

    def test_non_fp8_uses_sparse_flash_attention(self):
        backend = self._backend(store_fp8=False)
        out = torch.zeros(2, 1, 8)
        with patch.object(
            ab.torch_npu, "npu_sparse_flash_attention", return_value=(out, None, None)
        ) as kernel:
            result = backend.do_cp_balance_attn(
                torch.zeros(2, 1, 8),
                torch.zeros(4, 1, 8),
                torch.zeros(2, 1, 4),
                torch.zeros(4, 1, 4),
                torch.zeros(2, 4, dtype=torch.long),
                SimpleNamespace(scaling=0.1),
                torch.tensor([1, 2], dtype=torch.int32),
                torch.tensor([2, 3], dtype=torch.int32),
            )
        self.assertIs(result, out)
        kernel.assert_called_once()

    def test_fp8_delegates_to_fp8_sparse(self):
        backend = self._backend(store_fp8=True)
        out = torch.zeros(2, 1, 8)
        with patch.object(
            AscendAttnBackend, "_forward_fp8_sparse", return_value=out
        ) as fp8:
            result = backend.do_cp_balance_attn(
                torch.zeros(2, 1, 8),
                torch.zeros(4, 1, 8, dtype=torch.float8_e4m3fn),
                torch.zeros(2, 1, 4),
                torch.zeros(4, 1, 4),
                torch.zeros(2, 4, dtype=torch.long),
                SimpleNamespace(scaling=0.1),
                torch.tensor([1, 2], dtype=torch.int32),
                torch.tensor([2, 3], dtype=torch.int32),
            )
        self.assertIs(result, out)
        fp8.assert_called_once()


class TestForwardFp8Sparse(CustomTestCase):
    def test_requires_bf16_queries(self):
        backend = _bare(
            forward_metadata=_meta(block_tables=torch.zeros(1, 4)),
            qk_rope_head_dim=4,
        )
        with self.assertRaises(AssertionError):
            backend._forward_fp8_sparse(
                torch.zeros(2, 1, 8, dtype=torch.float32),
                torch.zeros(2, 1, 4, dtype=torch.float32),
                torch.zeros(4, 1, 8, dtype=torch.float8_e4m3fn),
                torch.zeros(2, 4, dtype=torch.long),
                SimpleNamespace(scaling=0.1),
                torch.tensor([1, 2], dtype=torch.int32),
                torch.tensor([2, 3], dtype=torch.int32),
            )

    def test_calls_quant_kernel(self):
        backend = _bare(
            forward_metadata=_meta(block_tables=torch.zeros(1, 4)),
            qk_rope_head_dim=4,
            token_to_kv_pool=SimpleNamespace(),
        )
        out = torch.zeros(2, 1, 8)
        with patch.object(
            ab,
            "kv_quant_sparse_flash_attention_torch_npu",
            return_value=out,
        ) as kernel:
            result = backend._forward_fp8_sparse(
                torch.zeros(2, 1, 8, dtype=torch.bfloat16),
                torch.zeros(2, 1, 4, dtype=torch.bfloat16),
                torch.zeros(4, 1, 12, dtype=torch.float8_e4m3fn),
                torch.zeros(2, 4, dtype=torch.long),
                SimpleNamespace(scaling=0.1),
                torch.tensor([1, 2], dtype=torch.int32),
                torch.tensor([2, 3], dtype=torch.int32),
            )
        self.assertIs(result, out)
        kernel.assert_called_once()
        _, kwargs = kernel.call_args
        self.assertEqual(kwargs["key_quant_mode"], 2)


class TestDoCpAttnFia(CustomTestCase):
    def test_runs_strategy_and_closure(self):
        page_size = 2
        backend = _bare(
            page_size=page_size,
            device="cpu",
            forward_metadata=_meta(block_tables=torch.zeros(1, 4, dtype=torch.int32)),
            fia_mask=torch.zeros(4, 4, dtype=torch.bool),
        )
        layer: Any = SimpleNamespace(
            tp_q_head_num=1,
            tp_k_head_num=1,
            tp_v_head_num=1,
            qk_head_dim=8,
            v_head_dim=8,
            scaling=0.1,
        )
        k_cache = torch.zeros(4, 1, 8)
        v_cache = torch.zeros(4, 1, 8)
        q = torch.zeros(2, 1, 8)
        kernel_out = torch.zeros(2, 1, 8)

        def run_attention(q_cp, fb, device, fn, attention_backend=None):
            self.assertEqual(q_cp.shape, (2, 1, 8))
            self.assertIsNotNone(attention_backend)
            return fn(
                q_cp,
                torch.tensor([0, 2], dtype=torch.int32),
                torch.tensor([2], dtype=torch.int32),
                2,
            )

        strategy = SimpleNamespace(cp_size=2, run_attention=run_attention)
        with (
            patch.object(ab, "get_cp_strategy", return_value=strategy),
            patch.object(
                ab,
                "fused_infer_attention_score",
                return_value=(kernel_out, None),
            ) as kernel,
        ):
            result = backend.do_cp_attn_fia(
                q, k_cache, v_cache, layer, SimpleNamespace()
            )
        self.assertEqual(result.shape, (2, 8))
        kernel.assert_called_once()
        _, kwargs = kernel.call_args
        self.assertEqual(kwargs["actual_seq_lengths"], [2])
        self.assertEqual(kwargs["actual_seq_lengths_kv"], [2])


class TestForwardSparse(CustomTestCase):
    def _backend(self, **overrides):
        attrs = dict(
            qk_rope_head_dim=4,
            kv_lora_rank=8,
            kv_cache_dtype=torch.bfloat16,
            dsa_dcp_target=False,
            dcp_fp8_sparse_attention=MagicMock(),
            speculative_num_draft_tokens=1,
        )
        attrs.update(overrides)
        backend = _bare(**attrs)
        pool = MagicMock()
        pool.get_kv_buffer.return_value = (
            torch.zeros(4, 1, 8),
            torch.zeros(4, 1, 4),
        )
        pool.layer_shard_enabled = False
        # The pool, not ``kv_cache_dtype``, now picks the quantized path.
        pool.dsa_kv_cache_store_fp8 = False
        # A plain pool is its own view; ``wrapped_view`` returns None.
        pool.layer_router.wrapped_view.return_value = None
        backend.token_to_kv_pool = pool
        backend.forward_metadata = _meta(
            block_tables=torch.zeros(1, 4, dtype=torch.int32),
            actual_seq_lengths_q=torch.tensor([1, 3], dtype=torch.int32),
            actual_seq_lengths_kv=torch.tensor([2, 3], dtype=torch.int32),
            seq_lens=torch.tensor([2, 3]),
            seq_lens_cpu_int=torch.tensor([2, 3], dtype=torch.int32),
        )
        return backend

    def _layer(self, num_heads=1) -> Any:
        return SimpleNamespace(
            layer_id=0,
            tp_k_head_num=1,
            tp_q_head_num=num_heads,
            qk_head_dim=8,
            v_head_dim=8,
            head_dim=8,
            scaling=0.1,
        )

    def _fb(self, **overrides) -> Any:
        attrs = dict(
            forward_mode=ForwardMode.EXTEND,
            out_cache_loc=torch.tensor([0, 1, 2]),
            extend_seq_lens=torch.tensor([1, 2]),
            extend_prefix_lens_cpu=None,
            attn_cp_metadata=None,
            attn_dcp_metadata=None,
        )
        attrs.update(overrides)
        return SimpleNamespace(**attrs)

    def _inputs(self, num_heads=1):
        return dict(
            q=torch.zeros(3, num_heads, 8),
            k=torch.zeros(3, 1, 8),
            v=torch.zeros(3, 1, 8),
            q_rope=torch.zeros(3, num_heads, 4),
            k_rope=torch.zeros(3, 1, 4),
        )

    def test_prefill_bf16_path(self):
        backend = self._backend()
        out = torch.zeros(3, 1, 8)
        with (
            patch.object(ab, "get_dsa_token_shard_plan", return_value=None),
            patch.object(ab, "is_dsa_enable_prefill_cp", return_value=False),
            patch.object(
                ab.torch_npu,
                "npu_sparse_flash_attention",
                return_value=(out, None, None),
            ) as kernel,
        ):
            result = backend.forward_sparse(
                self._inputs()["q"],
                self._inputs()["k"],
                self._inputs()["v"],
                self._layer(),
                self._fb(),
                save_kv_cache=True,
                q_rope=self._inputs()["q_rope"],
                k_rope=self._inputs()["k_rope"],
                topk_indices=torch.zeros(3, 4, dtype=torch.long),
            )
        self.assertIs(result, out)
        kernel.assert_called_once()

    def test_pads_query_heads_to_power_of_two(self):
        backend = self._backend()
        out = torch.zeros(3, 4, 8)
        with (
            patch.object(ab, "get_dsa_token_shard_plan", return_value=None),
            patch.object(ab, "is_dsa_enable_prefill_cp", return_value=False),
            patch.object(
                ab.torch_npu,
                "npu_sparse_flash_attention",
                return_value=(out, None, None),
            ) as kernel,
        ):
            result = backend.forward_sparse(
                self._inputs(3)["q"],
                self._inputs(3)["k"],
                self._inputs(3)["v"],
                self._layer(num_heads=3),
                self._fb(),
                save_kv_cache=False,
                q_rope=self._inputs(3)["q_rope"],
                k_rope=self._inputs(3)["k_rope"],
                topk_indices=torch.zeros(3, 4, dtype=torch.long),
            )
        # padded 3 -> 4 then sliced back to 3
        self.assertEqual(result.shape, (3, 3, 8))
        _, kwargs = kernel.call_args
        self.assertEqual(kwargs["query"].shape, (3, 4, 8))

    def test_fp8_cache_uses_fp8_sparse(self):
        backend = self._backend(kv_cache_dtype=torch.float8_e4m3fn)
        backend.token_to_kv_pool.dsa_kv_cache_store_fp8 = True
        out = torch.zeros(3, 1, 8)
        with (
            patch.object(ab, "get_dsa_token_shard_plan", return_value=None),
            patch.object(ab, "is_dsa_enable_prefill_cp", return_value=False),
            patch.object(
                AscendAttnBackend, "_forward_fp8_sparse", return_value=out
            ) as fp8,
        ):
            result = backend.forward_sparse(
                self._inputs()["q"],
                self._inputs()["k"],
                self._inputs()["v"],
                self._layer(),
                self._fb(),
                save_kv_cache=False,
                q_rope=self._inputs()["q_rope"],
                k_rope=self._inputs()["k_rope"],
                topk_indices=torch.zeros(3, 4, dtype=torch.long),
            )
        self.assertIs(result, out)
        fp8.assert_called_once()

    def test_dcp_target_uses_dcp_sparse(self):
        backend = self._backend(dsa_dcp_target=True)
        out = torch.zeros(3, 1, 8)
        with (
            patch.object(ab, "get_dsa_token_shard_plan", return_value=None),
            patch.object(ab, "is_dsa_enable_prefill_cp", return_value=False),
            patch.object(ab, "forward_dcp_sparse_attention", return_value=out) as dcp,
        ):
            result = backend.forward_sparse(
                self._inputs()["q"],
                self._inputs()["k"],
                self._inputs()["v"],
                self._layer(),
                self._fb(),
                save_kv_cache=False,
                q_rope=self._inputs()["q_rope"],
                k_rope=self._inputs()["k_rope"],
                topk_indices=torch.zeros(3, 4, dtype=torch.long),
            )
        self.assertIs(result, out)
        dcp.assert_called_once()

    def test_prefill_cp_uses_balance_attn(self):
        backend = self._backend()
        out = torch.zeros(3, 1, 8)
        with (
            patch.object(ab, "get_dsa_token_shard_plan", return_value=None),
            patch.object(ab, "is_dsa_enable_prefill_cp", return_value=True),
            patch.object(
                AscendAttnBackend, "do_cp_balance_attn", return_value=out
            ) as bal,
        ):
            result = backend.forward_sparse(
                self._inputs()["q"],
                self._inputs()["k"],
                self._inputs()["v"],
                self._layer(),
                self._fb(attn_cp_metadata=object()),
                save_kv_cache=False,
                q_rope=self._inputs()["q_rope"],
                k_rope=self._inputs()["k_rope"],
                topk_indices=torch.zeros(3, 4, dtype=torch.long),
            )
        self.assertIs(result, out)
        bal.assert_called_once()

    def test_dcp_extend_kv_uses_gathered(self):
        backend = self._backend()
        out = torch.zeros(3, 1, 8)
        dcp_meta = NPUDecodeContextParallelMetadata(extend_kv=(object(), object()))
        with (
            patch.object(ab, "get_dsa_token_shard_plan", return_value=None),
            patch.object(ab, "is_dsa_enable_prefill_cp", return_value=False),
            patch.object(
                AscendAttnBackend, "_forward_sparse_dcp_gathered", return_value=out
            ) as gathered,
        ):
            result = backend.forward_sparse(
                self._inputs()["q"],
                self._inputs()["k"],
                self._inputs()["v"],
                self._layer(),
                self._fb(attn_dcp_metadata=dcp_meta),
                save_kv_cache=False,
                q_rope=self._inputs()["q_rope"],
                k_rope=self._inputs()["k_rope"],
                topk_indices=torch.zeros(3, 4, dtype=torch.long),
            )
        self.assertIs(result, out)
        gathered.assert_called_once()

    def test_zero_rope_arch35(self):
        backend = self._backend(qk_rope_head_dim=0)
        backend.forward_metadata = _meta(
            block_tables=torch.zeros(1, 4, dtype=torch.int32),
            actual_seq_lengths_q=torch.tensor([1, 3], dtype=torch.int32),
            actual_seq_lengths_kv=torch.tensor([2, 3], dtype=torch.int32),
        )
        out = torch.zeros(3, 1, 8)
        with (
            patch.object(ab, "get_dsa_token_shard_plan", return_value=None),
            patch.object(ab, "is_dsa_enable_prefill_cp", return_value=False),
            patch.object(ab, "is_npu_arch35", return_value=True),
            patch.object(
                ab.torch_npu,
                "npu_sparse_flash_attention",
                return_value=(out, None, None),
            ) as kernel,
        ):
            backend.forward_sparse(
                self._inputs()["q"],
                self._inputs()["k"],
                self._inputs()["v"],
                self._layer(),
                self._fb(),
                save_kv_cache=False,
                q_rope=self._inputs()["q_rope"],
                k_rope=self._inputs()["k_rope"],
                topk_indices=torch.zeros(3, 4, dtype=torch.long),
            )
        _, kwargs = kernel.call_args
        self.assertEqual(kwargs["query_rope"].shape, (3, 1, 64))
        self.assertEqual(kwargs["key_rope"].shape[-1], 64)

    def test_zero_rope_non_arch35(self):
        backend = self._backend(qk_rope_head_dim=0)
        backend.forward_metadata = _meta(
            block_tables=torch.zeros(1, 4, dtype=torch.int32),
            actual_seq_lengths_q=torch.tensor([1, 3], dtype=torch.int32),
            actual_seq_lengths_kv=torch.tensor([2, 3], dtype=torch.int32),
        )
        out = torch.zeros(3, 1, 8)
        with (
            patch.object(ab, "get_dsa_token_shard_plan", return_value=None),
            patch.object(ab, "is_dsa_enable_prefill_cp", return_value=False),
            patch.object(ab, "is_npu_arch35", return_value=False),
            patch.object(
                ab.torch_npu,
                "npu_sparse_flash_attention",
                return_value=(out, None, None),
            ) as kernel,
        ):
            backend.forward_sparse(
                self._inputs()["q"],
                self._inputs()["k"],
                self._inputs()["v"],
                self._layer(),
                self._fb(),
                save_kv_cache=False,
                q_rope=self._inputs()["q_rope"],
                k_rope=self._inputs()["k_rope"],
                topk_indices=torch.zeros(3, 4, dtype=torch.long),
            )
        _, kwargs = kernel.call_args
        self.assertEqual(kwargs["query_rope"].shape, (3, 1, 64))

    def test_decode_without_metadata_builds_arange(self):
        backend = self._backend()
        backend.forward_metadata = _meta(
            block_tables=torch.zeros(1, 4, dtype=torch.int32),
            actual_seq_lengths_q=None,
            actual_seq_lengths_kv=None,
            seq_lens_cpu_int=None,
            seq_lens=torch.tensor([5]),
        )
        out = torch.zeros(1, 1, 8)
        with (
            patch.object(ab, "get_dsa_token_shard_plan", return_value=None),
            patch.object(ab, "is_dsa_enable_prefill_cp", return_value=False),
            patch.object(
                ab.torch_npu,
                "npu_sparse_flash_attention",
                return_value=(out, None, None),
            ) as kernel,
        ):
            backend.forward_sparse(
                torch.zeros(1, 1, 8),
                torch.zeros(1, 1, 8),
                torch.zeros(1, 1, 8),
                self._layer(),
                self._fb(
                    forward_mode=ForwardMode.DECODE,
                    out_cache_loc=torch.tensor([0]),
                ),
                save_kv_cache=False,
                q_rope=torch.zeros(1, 1, 4),
                k_rope=torch.zeros(1, 1, 4),
                topk_indices=torch.zeros(1, 4, dtype=torch.long),
            )
        _, kwargs = kernel.call_args
        self.assertEqual(kwargs["actual_seq_lengths_query"].tolist(), [1])
        # falls back to seq_lens
        self.assertEqual(kwargs["actual_seq_lengths_kv"].tolist(), [5])

    def test_decode_target_verify_uses_draft_width(self):
        backend = self._backend(speculative_num_draft_tokens=2)
        backend.forward_metadata = _meta(
            block_tables=torch.zeros(1, 4, dtype=torch.int32),
            actual_seq_lengths_q=None,
            actual_seq_lengths_kv=torch.tensor([4, 4], dtype=torch.int32),
        )
        out = torch.zeros(2, 1, 8)
        with (
            patch.object(ab, "get_dsa_token_shard_plan", return_value=None),
            patch.object(ab, "is_dsa_enable_prefill_cp", return_value=False),
            patch.object(
                ab.torch_npu,
                "npu_sparse_flash_attention",
                return_value=(out, None, None),
            ) as kernel,
        ):
            backend.forward_sparse(
                torch.zeros(2, 1, 8),
                torch.zeros(2, 1, 8),
                torch.zeros(2, 1, 8),
                self._layer(),
                self._fb(
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    out_cache_loc=torch.tensor([0, 1]),
                ),
                save_kv_cache=False,
                q_rope=torch.zeros(2, 1, 4),
                k_rope=torch.zeros(2, 1, 4),
                topk_indices=torch.zeros(2, 4, dtype=torch.long),
            )
        _, kwargs = kernel.call_args
        self.assertEqual(kwargs["actual_seq_lengths_query"].tolist(), [2])

    def test_layer_shard_enabled_cp_writes_full(self):
        backend = self._backend()
        backend.token_to_kv_pool.layer_shard_enabled = True
        out = torch.zeros(3, 1, 8)
        with (
            patch.object(ab, "get_dsa_token_shard_plan", return_value=None),
            patch.object(ab, "is_dsa_enable_prefill_cp", return_value=False),
            patch.object(ab, "dsa_use_prefill_cp", return_value=True),
            patch.object(
                ab.torch_npu,
                "npu_sparse_flash_attention",
                return_value=(out, None, None),
            ),
        ):
            backend.forward_sparse(
                self._inputs()["q"],
                self._inputs()["k"],
                self._inputs()["v"],
                self._layer(),
                self._fb(extend_prefix_lens_cpu=[0, 0]),
                save_kv_cache=True,
                q_rope=self._inputs()["q_rope"],
                k_rope=self._inputs()["k_rope"],
                topk_indices=torch.zeros(3, 4, dtype=torch.long),
            )
        _, kwargs = backend.token_to_kv_pool.set_kv_buffer.call_args
        self.assertTrue(kwargs["cp_gathered_full"])
        self.assertFalse(kwargs["cp_gathered_chunk"])

    def test_layer_shard_enabled_with_prefix_writes_chunk(self):
        backend = self._backend()
        backend.token_to_kv_pool.layer_shard_enabled = True
        out = torch.zeros(3, 1, 8)
        with (
            patch.object(ab, "get_dsa_token_shard_plan", return_value=None),
            patch.object(ab, "is_dsa_enable_prefill_cp", return_value=False),
            patch.object(ab, "dsa_use_prefill_cp", return_value=True),
            patch.object(
                ab.torch_npu,
                "npu_sparse_flash_attention",
                return_value=(out, None, None),
            ),
        ):
            backend.forward_sparse(
                self._inputs()["q"],
                self._inputs()["k"],
                self._inputs()["v"],
                self._layer(),
                self._fb(extend_prefix_lens_cpu=[1, 0]),
                save_kv_cache=True,
                q_rope=self._inputs()["q_rope"],
                k_rope=self._inputs()["k_rope"],
                topk_indices=torch.zeros(3, 4, dtype=torch.long),
            )
        _, kwargs = backend.token_to_kv_pool.set_kv_buffer.call_args
        self.assertFalse(kwargs["cp_gathered_full"])
        self.assertTrue(kwargs["cp_gathered_chunk"])


class TestForwardDllm(CustomTestCase):
    def _backend(self, seq_lens_int, extend_int):
        backend = _bare(page_size=2, runner_ids=None)
        backend.forward_metadata = _meta(
            seq_lens_cpu_int=seq_lens_int,
            seq_lens_cpu_list=[4, 4],
            extend_seq_lens_cpu_int=extend_int,
            seq_lens_list_cumsum=[2, 4],
            block_tables=torch.zeros(1, 4, dtype=torch.int32),
            swa_out_cache_loc=None,
        )
        pool = MagicMock()
        pool.get_key_buffer.return_value = torch.zeros(4, 1, 8)
        pool.get_value_buffer.return_value = torch.zeros(4, 1, 8)
        backend.token_to_kv_pool = pool
        return backend

    def _layer(self) -> Any:
        return SimpleNamespace(
            layer_id=0,
            tp_k_head_num=1,
            tp_q_head_num=1,
            tp_v_head_num=1,
            qk_head_dim=8,
            v_head_dim=8,
            scaling=0.1,
        )

    def test_eagle_lists_from_tensors(self):
        backend = self._backend(
            torch.tensor([4, 4], dtype=torch.int32),
            torch.tensor([2, 2], dtype=torch.int32),
        )
        q = torch.zeros(4, 1, 8)
        k = torch.zeros(4, 1, 8)
        v = torch.zeros(4, 1, 8)
        out = torch.zeros(4, 1, 8)
        kernel = MagicMock(return_value=(out, None))
        with patch.object(ab, "fused_infer_attention_score", kernel):
            result = backend.forward_dllm(
                q,
                k,
                v,
                self._layer(),
                SimpleNamespace(out_cache_loc=torch.tensor([0, 1, 2, 3])),
                save_kv_cache=True,
            )
        self.assertEqual(result.shape, (4, 8))
        _, kwargs = kernel.call_args
        self.assertEqual(kwargs["actual_seq_lengths_kv"], [4, 4])
        self.assertEqual(kwargs["actual_seq_lengths"], [2, 4])

    def test_capture_uses_cached_lists(self):
        backend = self._backend(None, None)
        q = torch.zeros(4, 1, 8)
        k = torch.zeros(4, 1, 8)
        v = torch.zeros(4, 1, 8)
        out = torch.zeros(4, 1, 8)
        kernel = MagicMock(return_value=(out, None))
        with patch.object(ab, "fused_infer_attention_score", kernel):
            backend.forward_dllm(
                q,
                k,
                v,
                self._layer(),
                SimpleNamespace(out_cache_loc=torch.tensor([0, 1, 2, 3])),
                save_kv_cache=False,
            )
        _, kwargs = kernel.call_args
        self.assertEqual(kwargs["actual_seq_lengths_kv"], [4, 4])
        self.assertEqual(kwargs["actual_seq_lengths"], [2, 4])
        backend.token_to_kv_pool.set_kv_buffer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
