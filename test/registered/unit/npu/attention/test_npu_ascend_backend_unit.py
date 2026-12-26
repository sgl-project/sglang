"""Unit tests for AscendAttnBackend."""

import sys
import unittest
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, patch

import torch

# Loaded before the NPU stubs below: importing transformers runs accelerate's
# find_spec("torch_npu") and must see a CPU-only environment.
import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=15, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention import ascend_backend as ab  # noqa: E402
from sglang.srt.hardware_backend.npu.attention.ascend_backend import (  # noqa: E402
    AscendAttnBackend,
    AscendAttnMaskBuilder,
    AscendAttnMultiStepDraftBackend,
    ForwardMetadata,
    _cp_allgather_and_save_kv_npu,
)
from sglang.srt.hardware_backend.npu.dcp_extend_gather import (  # noqa: E402
    NPUDecodeContextParallelMetadata,
)
from sglang.srt.layers.radix_attention import RadixAttention  # noqa: E402
from sglang.srt.model_executor.forward_batch_info import ForwardBatch  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner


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
                None,
                self._dcp_meta(),
                None,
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
                None,
                self._dcp_meta(),
                None,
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
                None,
                self._dcp_meta(),
                None,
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
        backend = _bare(qk_rope_head_dim=4)
        with self.assertRaises(AssertionError):
            backend._forward_fp8_sparse(
                torch.zeros(2, 1, 8, dtype=torch.float32),
                torch.zeros(2, 1, 4, dtype=torch.float32),
                torch.zeros(4, 1, 8, dtype=torch.float8_e4m3fn),
                torch.zeros(2, 4, dtype=torch.long),
                SimpleNamespace(scaling=0.1),
                torch.tensor([1, 2], dtype=torch.int32),
                torch.tensor([2, 3], dtype=torch.int32),
                block_table=torch.zeros(2, 4, dtype=torch.int32),
            )

    def test_calls_quant_kernel(self):
        backend = _bare(
            qk_rope_head_dim=4,
            token_to_kv_pool=SimpleNamespace(),
        )
        block_table = torch.zeros(2, 4, dtype=torch.int32)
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
                block_table=block_table,
            )
        self.assertIs(result, out)
        kernel.assert_called_once()
        _, kwargs = kernel.call_args
        self.assertIs(kwargs["block_table"], block_table)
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


def _layer(**attrs) -> RadixAttention:
    """A real RadixAttention carrying the attributes the predicates read.

    Constructing the real class keeps the helpers type-correct; the class only
    stores plain attributes in ``__init__``, so no device is needed.
    """
    layer = RadixAttention(
        num_heads=1,
        head_dim=attrs.pop("qk_head_dim", 128),
        scaling=1.0,
        num_kv_heads=1,
        layer_id=0,
        v_head_dim=attrs.pop("v_head_dim", -1),
    )
    for key, value in attrs.items():
        setattr(layer, key, value)
    return layer


def _forward_batch(**attrs) -> ForwardBatch:
    """A ForwardBatch built without its dataclass ``__init__``.

    Fields are set by name, so a case only declares the ones it reads.
    """
    fb = object.__new__(ForwardBatch)
    for key, value in attrs.items():
        setattr(fb, key, value)
    return fb


def _model_runner(**attrs) -> "ModelRunner":
    """A ModelRunner stand-in; the code under test only reads these fields.

    The real module is only imported for typing: pulling it in at run time costs
    seconds and interacts with the NPU stubs above.
    """
    return SimpleNamespace(**attrs)


class TestMaskBuilderInit(CustomTestCase):
    def test_builds_all_mask_caches(self):
        model_runner = _model_runner(dtype=torch.float16)
        builder = AscendAttnMaskBuilder(
            model_runner, "cpu", use_fia=True, use_mla=False
        )
        self.assertTrue(builder.use_fia)
        self.assertIs(builder.model_runner, model_runner)
        self.assertEqual(builder.device, "cpu")
        self.assertEqual(builder.mask.shape, (128, 128))
        self.assertEqual(builder.mask.dtype, torch.float16)
        self.assertEqual(builder.fia_mask.shape, (2048, 2048))
        self.assertEqual(builder.fia_mask.dtype, torch.bool)
        self.assertEqual(builder.mtp_mask.shape, (2048, 2048))
        self.assertEqual(builder.mixed_chunk_attn_mask.shape, (2048, 2048))
        self.assertEqual(builder.mixed_chunk_attn_mask.dtype, torch.int8)

    def test_bf16_model_dtype(self):
        builder = AscendAttnMaskBuilder(
            _model_runner(dtype=torch.bfloat16), "cpu", use_fia=False, use_mla=True
        )
        self.assertEqual(builder.mask.dtype, torch.bfloat16)
        self.assertFalse(builder.use_fia)


class TestLayerPredicates(CustomTestCase):
    def test_is_swa_layer_true(self):
        backend = _bare(is_hybrid_swa=True)
        self.assertTrue(backend._is_swa_layer(_layer(sliding_window_size=512)))

    def test_is_swa_layer_not_hybrid(self):
        backend = _bare(is_hybrid_swa=False)
        self.assertFalse(backend._is_swa_layer(_layer(sliding_window_size=512)))

    def test_is_swa_layer_none_window(self):
        backend = _bare(is_hybrid_swa=True)
        self.assertFalse(backend._is_swa_layer(_layer(sliding_window_size=None)))

    def test_is_swa_layer_full_window(self):
        backend = _bare(is_hybrid_swa=True)
        self.assertFalse(backend._is_swa_layer(_layer(sliding_window_size=-1)))

    def test_can_use_tnd_equal_dims(self):
        for dim in (128, 192, 256):
            self.assertTrue(
                AscendAttnBackend._can_use_tnd(_layer(qk_head_dim=dim, v_head_dim=dim))
            )

    def test_can_use_tnd_192_128(self):
        self.assertTrue(
            AscendAttnBackend._can_use_tnd(_layer(qk_head_dim=192, v_head_dim=128))
        )

    def test_can_use_tnd_unsupported(self):
        self.assertFalse(
            AscendAttnBackend._can_use_tnd(_layer(qk_head_dim=128, v_head_dim=64))
        )
        self.assertFalse(
            AscendAttnBackend._can_use_tnd(_layer(qk_head_dim=64, v_head_dim=64))
        )


class TestUsesDcpPartialAttention(CustomTestCase):
    def test_no_dcp(self):
        backend = _bare(dcp_size=1)
        fb = _forward_batch(forward_mode=ForwardMode.DECODE)
        self.assertFalse(backend.uses_dcp_partial_attention(fb))

    def test_dsa_extend_gather_plan_present(self):
        backend = _bare(dcp_size=2, use_dsa=True)
        fb = _forward_batch(
            forward_mode=ForwardMode.DECODE,
            attn_dcp_metadata=NPUDecodeContextParallelMetadata(
                extend_gather_plan=object()
            ),
        )
        self.assertFalse(backend.uses_dcp_partial_attention(fb))

    def test_dsa_decode_partial(self):
        backend = _bare(dcp_size=2, use_dsa=True)
        fb = _forward_batch(forward_mode=ForwardMode.DECODE, attn_dcp_metadata=None)
        with patch.object(ab, "dsa_use_prefill_cp", return_value=False):
            self.assertTrue(backend.uses_dcp_partial_attention(fb))

    def test_dsa_idle_not_partial(self):
        backend = _bare(dcp_size=2, use_dsa=True)
        fb = _forward_batch(forward_mode=ForwardMode.IDLE, attn_dcp_metadata=None)
        with patch.object(ab, "dsa_use_prefill_cp", return_value=False):
            self.assertFalse(backend.uses_dcp_partial_attention(fb))

    def test_dsa_prefill_cp_not_partial(self):
        backend = _bare(dcp_size=2, use_dsa=True)
        fb = _forward_batch(forward_mode=ForwardMode.DECODE, attn_dcp_metadata=None)
        with patch.object(ab, "dsa_use_prefill_cp", return_value=True):
            self.assertFalse(backend.uses_dcp_partial_attention(fb))

    def test_mla_decode_partial(self):
        backend = _bare(dcp_size=2, use_dsa=False, use_mla=True)
        fb = _forward_batch(forward_mode=ForwardMode.DECODE)
        self.assertTrue(backend.uses_dcp_partial_attention(fb))

    def test_mla_target_verify_partial(self):
        backend = _bare(dcp_size=2, use_dsa=False, use_mla=True)
        fb = _forward_batch(forward_mode=ForwardMode.TARGET_VERIFY)
        self.assertTrue(backend.uses_dcp_partial_attention(fb))

    def test_mla_extend_not_partial(self):
        backend = _bare(dcp_size=2, use_dsa=False, use_mla=True)
        fb = _forward_batch(forward_mode=ForwardMode.EXTEND)
        self.assertFalse(backend.uses_dcp_partial_attention(fb))

    def test_not_mla_not_partial(self):
        backend = _bare(dcp_size=2, use_dsa=False, use_mla=False)
        fb = _forward_batch(forward_mode=ForwardMode.DECODE)
        self.assertFalse(backend.uses_dcp_partial_attention(fb))


class TestUpdateVerifyBuffers(CustomTestCase):
    def test_noop_returns_none(self):
        backend = _bare()
        self.assertIsNone(
            backend.update_verify_buffers_to_fill_after_draft(MagicMock(), 1)
        )


class TestPadTopkIndices(CustomTestCase):
    def test_exact_rows_passthrough(self):
        backend = _bare()
        topk = torch.arange(6).reshape(3, 2)
        self.assertIs(backend._pad_topk_indices(topk, 3), topk)

    def test_pads_with_negative_one(self):
        backend = _bare()
        topk = torch.tensor([[1, 2], [3, 4]])
        padded = backend._pad_topk_indices(topk, 4)
        self.assertEqual(padded.shape, (4, 2))
        self.assertTrue(torch.equal(padded[:2], topk))
        self.assertTrue(torch.all(padded[2:] == -1))

    def test_pad_preserves_dtype(self):
        backend = _bare()
        topk = torch.tensor([[1, 2]], dtype=torch.int32)
        padded = backend._pad_topk_indices(topk, 3)
        self.assertEqual(padded.dtype, torch.int32)

    def test_rows_exceed_tokens_raises(self):
        backend = _bare()
        with self.assertRaises(AssertionError):
            backend._pad_topk_indices(torch.zeros(5, 2, dtype=torch.long), 3)


class TestCudaGraphFillValue(CustomTestCase):
    def test_returns_zero(self):
        self.assertEqual(_bare().get_cuda_graph_seq_len_fill_value(), 0)


class TestGenerateAlibiBias(CustomTestCase):
    def test_extend_adds_super_mask(self):
        backend = _bare()
        slopes = torch.tensor([0.5, 0.25], dtype=torch.float32)
        bias = backend.generate_alibi_bias(
            q_seq_len=4,
            kv_seq_len=8,
            slopes=slopes,
            num_heads=2,
            device=torch.device("cpu"),
            is_extend=True,
            dtype=torch.bfloat16,
        )
        self.assertEqual(bias.shape, (2, 4, 8))
        self.assertEqual(bias.dtype, torch.bfloat16)
        # Causal prefix [0, 0] is unmasked -> equals the raw alibi value (0).
        self.assertEqual(bias[0, 0, 0].item(), 0.0)
        # A future position is masked to -inf.
        self.assertTrue(torch.isinf(bias[0, 0, 7]))

    def test_decode_returns_raw_bias(self):
        backend = _bare()
        slopes = torch.tensor([0.5, 0.25], dtype=torch.float32)
        bias = backend.generate_alibi_bias(
            q_seq_len=1,
            kv_seq_len=4,
            slopes=slopes,
            num_heads=2,
            device=torch.device("cpu"),
            is_extend=False,
            dtype=torch.bfloat16,
        )
        self.assertEqual(bias.shape, (2, 1, 4))
        self.assertFalse(torch.isinf(bias).any())

    def test_caches_buffers_between_calls(self):
        backend = _bare()
        slopes = torch.tensor([1.0], dtype=torch.float32)
        first = backend.generate_alibi_bias(
            2, 2, slopes, 1, torch.device("cpu"), is_extend=False, dtype=torch.bfloat16
        )
        cached_alibi = backend.alibi_bias
        cached_mask = backend.super_mask
        second = backend.generate_alibi_bias(
            2, 2, slopes, 1, torch.device("cpu"), is_extend=False, dtype=torch.bfloat16
        )
        self.assertIs(backend.alibi_bias, cached_alibi)
        self.assertIs(backend.super_mask, cached_mask)
        self.assertTrue(torch.equal(first, second))


class TestAttnAlibi(CustomTestCase):
    def _inputs(self):
        num_heads, head_size = 2, 8
        block_size, num_blocks = 4, 4
        seq_len = 5
        k_cache = torch.randn(num_blocks, block_size, num_heads, head_size)
        v_cache = torch.randn(num_blocks, block_size, num_heads, head_size)
        q = torch.randn(seq_len, num_heads, head_size)
        block_tables = torch.tensor([[0, 1, 2, 3]])
        seq_lens = torch.tensor([seq_len])
        query_lens = torch.tensor([seq_len])
        return k_cache, v_cache, q, block_tables, seq_lens, query_lens

    def test_extend_without_slopes(self):
        backend = _bare()
        k_cache, v_cache, q, bt, seq_lens, query_lens = self._inputs()
        out = backend.attn_alibi(
            q,
            k_cache,
            v_cache,
            bt,
            seq_lens,
            query_lens,
            scale_value=0.125,
            num_heads=2,
            slopes=None,
            is_extend=True,
        )
        self.assertEqual(out.shape, (5, 16))
        self.assertEqual(out.dtype, q.dtype)

    def test_decode_without_slopes(self):
        backend = _bare()
        k_cache, v_cache, q, bt, seq_lens, _ = self._inputs()
        out = backend.attn_alibi(
            q,
            k_cache,
            v_cache,
            bt,
            seq_lens,
            torch.tensor([1]),
            scale_value=0.125,
            num_heads=2,
            slopes=None,
            is_extend=False,
        )
        self.assertEqual(out.shape, (1, 16))

    def test_extend_with_slopes_uses_bias(self):
        backend = _bare()
        k_cache, v_cache, q, bt, seq_lens, query_lens = self._inputs()
        slopes = torch.tensor([0.5, 0.25], dtype=torch.float32)
        with patch.object(
            AscendAttnBackend,
            "generate_alibi_bias",
            autospec=True,
            return_value=torch.zeros(2, 5, 5),
        ) as gen:
            out = backend.attn_alibi(
                q,
                k_cache,
                v_cache,
                bt,
                seq_lens,
                query_lens,
                scale_value=0.125,
                num_heads=2,
                slopes=slopes,
                is_extend=True,
            )
        gen.assert_called_once()
        self.assertEqual(out.shape, (5, 16))


class TestInitCudaGraphState(CustomTestCase):
    def _backend(self, **overrides):
        attrs = dict(
            device="cpu",
            max_kv_len=128,
            page_size=16,
            speculative_num_draft_tokens=None,
            dense_mla_dcp_target=False,
            dsa_dcp_target=False,
            dcp_size=1,
            is_hybrid_swa=False,
            use_sliding_window_kv_pool=False,
            use_fused_sparse_kv=False,
        )
        attrs.update(overrides)
        return _bare(**attrs)

    def test_base_block_tables(self):
        backend = self._backend()
        backend.init_cuda_graph_state(max_bs=4, max_num_tokens=16)
        self.assertEqual(
            backend.graph_metadata["block_tables"].shape, (4, (128 + 15) // 16)
        )
        self.assertEqual(backend.graph_metadata["block_tables"].dtype, torch.int32)

    def test_dense_mla_dcp_with_spec(self):
        backend = self._backend(
            dense_mla_dcp_target=True, speculative_num_draft_tokens=4, dcp_size=2
        )
        backend.init_cuda_graph_state(max_bs=2, max_num_tokens=8)
        self.assertIn("dcp_mtp_attn_mask", backend.graph_metadata)
        mask = backend.graph_metadata["dcp_mtp_attn_mask"]
        self.assertEqual(mask.shape[0], 2)
        self.assertEqual(mask.shape[1], 4)
        self.assertTrue(mask.all())

    def test_dsa_dcp_without_spec(self):
        backend = self._backend(dsa_dcp_target=True, dcp_size=2)
        backend.init_cuda_graph_state(max_bs=3, max_num_tokens=12)
        self.assertIn("dcp_block_tables", backend.graph_metadata)
        self.assertIn("dcp_seq_lens", backend.graph_metadata)
        self.assertIn("dcp_origin_out_cache_loc", backend.graph_metadata)
        self.assertEqual(
            backend.graph_metadata["dcp_origin_out_cache_loc"].shape, (12,)
        )
        self.assertNotIn("dcp_spec_block_tables", backend.graph_metadata)

    def test_dsa_dcp_with_spec(self):
        backend = self._backend(
            dsa_dcp_target=True, speculative_num_draft_tokens=4, dcp_size=2
        )
        backend.init_cuda_graph_state(max_bs=2, max_num_tokens=8)
        self.assertIn("dcp_spec_block_tables", backend.graph_metadata)
        self.assertIn("dcp_spec_seq_lens", backend.graph_metadata)
        self.assertEqual(backend.graph_metadata["dcp_spec_seq_lens"].shape, (2 * 4,))

    def test_hybrid_swa_buffers(self):
        backend = self._backend(is_hybrid_swa=True)
        backend.init_cuda_graph_state(max_bs=2, max_num_tokens=8)
        self.assertIn("block_tables_swa", backend.graph_metadata)
        self.assertIn("swa_mask", backend.graph_metadata)
        self.assertIn("swa_indices", backend.graph_metadata)
        self.assertEqual(backend.graph_metadata["swa_indices"].shape, ((128 + 15),))

    def test_sliding_window_kv_pool_loc(self):
        backend = self._backend(use_sliding_window_kv_pool=True)
        backend.init_cuda_graph_state(max_bs=2, max_num_tokens=8)
        self.assertEqual(backend.cuda_graph_swa_out_cache_loc.shape, (8,))
        self.assertEqual(backend.cuda_graph_swa_out_cache_loc.dtype, torch.int64)


class TestLoadCANNFlashAttn(CustomTestCase):
    def test_sdk_and_operator_availability(self):
        flash_attn = MagicMock()
        flash_attn_metadata = MagicMock()
        for version, detect_error, missing_wrapper, missing_native, warning in (
            ("9.2.0", None, False, False, None),
            ("9.3.0", None, False, False, "requires CANN 9.2.x"),
            (None, RuntimeError("missing SDK metadata"), False, False, "missing SDK"),
            ("9.2.0", None, True, False, "flash_attn_metadata is unavailable"),
            ("9.2.0", None, False, True, "flash_attn_metadata is unavailable"),
        ):
            with (
                self.subTest(
                    version=version,
                    missing_wrapper=missing_wrapper,
                    missing_native=missing_native,
                ),
                patch.dict(
                    sys.modules,
                    {
                        "sgl_kernel_npu.operators.utils.cann": SimpleNamespace(
                            detect_cann_version=MagicMock(
                                return_value=version, side_effect=detect_error
                            )
                        ),
                        "cann_ops_transformer": SimpleNamespace(
                            ops=SimpleNamespace(
                                flash_attn=flash_attn,
                                flash_attn_metadata=(
                                    None if missing_native else flash_attn_metadata
                                ),
                            )
                        ),
                    },
                ),
                patch.multiple(
                    "sgl_kernel_npu.operators.attention",
                    flash_attn=flash_attn,
                    flash_attn_metadata=None
                    if missing_wrapper
                    else flash_attn_metadata,
                    create=True,
                ),
            ):
                if warning is None:
                    self.assertEqual(
                        ab._load_cann_flash_attn(), (flash_attn, flash_attn_metadata)
                    )
                else:
                    with self.assertLogs(ab.logger, level="WARNING") as logs:
                        self.assertIsNone(ab._load_cann_flash_attn())
                    self.assertIn(warning, logs.output[-1])


class TestSelectAttentionPath(CustomTestCase):
    def test_context_parallelism_keeps_fia(self):
        model_runner = _model_runner(
            device="cpu",
            dtype=torch.bfloat16,
            page_size=128,
            is_draft_worker=False,
            is_hybrid_swa=False,
            use_mla_backend=False,
            kv_cache_dtype=torch.bfloat16,
            kv_cache_configurator=SimpleNamespace(modelslim_cache_layout=None),
            model_config=SimpleNamespace(
                attention_arch=ab.AttentionArch.MHA,
                dtype=torch.bfloat16,
                hf_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"]),
                has_attention_sinks=False,
                get_num_attention_heads=lambda tp_size: 4,
                get_num_kv_heads=lambda tp_size: 2,
                head_dim=128,
            ),
            spec_algorithm=SpeculativeAlgorithm.NONE,
            req_to_token_pool=SimpleNamespace(req_to_token=None, row_width=128),
            token_to_kv_pool=None,
            server_args=None,
        )
        parallel = SimpleNamespace(
            attn_cp_size=1, attn_tp_size=1, attn_dcp_size=1, attn_dcp_rank=0
        )
        with (
            ab.envs.SGLANG_NPU_USE_CANN_FLASH_ATTN.override(True),
            ab.envs.SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS.override(True),
            patch.object(ab.torch, "tensor", return_value=None),
            patch.object(ab, "get_parallel", return_value=parallel),
            patch.object(ab, "get_flags") as flags,
            patch.object(ab, "get_spec") as spec,
            patch.object(ab.DllmConfig, "from_server_args", return_value=None),
            patch.object(ab, "_load_cann_flash_attn") as load_flash_attn,
        ):
            flags.return_value.capture.enable_torch_compile = False
            spec.return_value.speculative_num_draft_tokens = None
            for cp_size, available, path in (
                (1, True, ab._AttentionPath.FLASH_ATTN),
                (1, False, ab._AttentionPath.FIA),
                (2, True, ab._AttentionPath.FIA),
            ):
                with self.subTest(cp_size=cp_size, available=available):
                    parallel.attn_cp_size = cp_size
                    load_flash_attn.reset_mock()
                    load_flash_attn.return_value = (
                        (MagicMock(), MagicMock()) if available else None
                    )
                    backend = AscendAttnBackend(model_runner)
                    if cp_size == 1:
                        load_flash_attn.assert_called_once_with()
                    else:
                        load_flash_attn.assert_not_called()
                    enabled = path is ab._AttentionPath.FLASH_ATTN
                    self.assertEqual(backend.use_flash_attn, enabled)
                    self.assertEqual(hasattr(backend, "flash_attn"), enabled)
                    self.assertEqual(backend.needs_cpu_seq_lens, not enabled)
                    for graph in (False, True):
                        for mode in (
                            ForwardMode.EXTEND,
                            ForwardMode.MIXED,
                            ForwardMode.DECODE,
                        ):
                            self.assertIs(
                                backend._create_forward_metadata(
                                    mode, graph=graph
                                ).attention_path,
                                path,
                            )

    def test_decode_metadata_selects_flash_mla_during_capture(self):
        backend = _bare(
            use_quant_flash_attn=False,
            use_flash_attn=False,
            use_flash_mla=True,
            enable_sparsity_driven_kv_offload=False,
            graph_metadata={"block_tables": torch.zeros(1, 2, dtype=torch.int32)},
            is_hybrid_swa=False,
            use_sliding_window_kv_pool=False,
            needs_cpu_seq_lens=False,
            dense_mla_dcp_target=False,
            q_head_num_padding=None,
        )
        eager = backend._create_forward_metadata(ForwardMode.DECODE)
        with patch.object(
            ab, "get_parallel", return_value=SimpleNamespace(dcp_enabled=False)
        ):
            captured = backend._init_cuda_graph_metadata(
                1, ForwardMode.DECODE, torch.tensor([128])
            )
        self.assertIs(eager.attention_path, ab._AttentionPath.FIA)
        self.assertIs(captured.attention_path, ab._AttentionPath.FLASH_MLA)
        self.assertIs(backend.graph_metadata[1], captured)


class TestPrepareFlashAttnMetadata(CustomTestCase):
    def _backend(self, **overrides):
        attrs = dict(
            device="cpu",
            flash_attn_num_heads=4,
            flash_attn_num_kv_heads=2,
            flash_attn_head_dim=128,
            flash_attn_metadata=MagicMock(
                return_value=torch.zeros(4, dtype=torch.int32)
            ),
            fa_num_heads=4,
            modelslim_cache_layout=SimpleNamespace(local_kv_heads=2, key_head_dim=128),
            quant_flash_attn_metadata=MagicMock(
                return_value=torch.zeros(4, dtype=torch.int32)
            ),
            speculative_step_id=0,
            graph_mode=False,
        )
        attrs.update(overrides)
        return _bare(**attrs)

    def test_extend_without_uniform_query_len(self):
        backend = self._backend()
        metadata = ForwardMetadata(
            uniform_query_len=None, attention_path=ab._AttentionPath.QUANT_FLASH_ATTN
        )
        seq_lens = torch.tensor([3, 4], dtype=torch.int32)
        backend._prepare_flash_attn_metadata(
            metadata,
            seq_lens,
            ForwardMode.EXTEND,
            extend_seq_lens=torch.tensor([3, 4], dtype=torch.int32),
        )
        self.assertIsNotNone(metadata.seq_lens)
        self.assertIsNotNone(metadata.cu_seqlens_q)
        self.assertEqual(metadata.seq_lens.tolist(), [3, 4])
        self.assertEqual(metadata.cu_seqlens_q.tolist(), [0, 3, 7])
        self.assertEqual(metadata.fa_layout_q_descale, "TND")
        self.assertIsNotNone(metadata.fa_metadata)

    def test_target_verify_offsets_by_query_len(self):
        backend = self._backend()
        metadata = ForwardMetadata(
            uniform_query_len=2, attention_path=ab._AttentionPath.QUANT_FLASH_ATTN
        )
        seq_lens = torch.tensor([5, 6], dtype=torch.int32)
        backend._prepare_flash_attn_metadata(
            metadata, seq_lens, ForwardMode.TARGET_VERIFY
        )
        self.assertIsNotNone(metadata.seq_lens)
        self.assertIsNotNone(metadata.cu_seqlens_q)
        self.assertEqual(metadata.seq_lens.tolist(), [7, 8])
        self.assertEqual(metadata.cu_seqlens_q.tolist(), [0, 2, 4])
        # groups=4//2=2, groups*query_len=4 <= 80 -> N2TGD
        self.assertEqual(metadata.fa_layout_q_descale, "N2TGD")

    def test_decode_with_spec_offsets_by_step(self):
        backend = self._backend(speculative_step_id=2)
        metadata = ForwardMetadata(
            uniform_query_len=1, attention_path=ab._AttentionPath.QUANT_FLASH_ATTN
        )
        seq_lens = torch.tensor([4], dtype=torch.int32)
        backend._prepare_flash_attn_metadata(
            metadata,
            seq_lens,
            ForwardMode.DECODE,
            spec_info=object(),
        )
        self.assertIsNotNone(metadata.seq_lens)
        self.assertEqual(metadata.seq_lens.tolist(), [7])

    def test_empty_batch_returns_early(self):
        backend = self._backend()
        metadata = ForwardMetadata(
            uniform_query_len=1, attention_path=ab._AttentionPath.QUANT_FLASH_ATTN
        )
        empty = torch.empty(0, dtype=torch.int32)
        backend._prepare_flash_attn_metadata(metadata, empty, ForwardMode.EXTEND)
        self.assertIsNotNone(metadata.cu_seqlens_q)
        self.assertIsNone(metadata.fa_metadata)

    def test_graph_mode_masks_padding(self):
        for quant in (False, True):
            with self.subTest(quant=quant):
                backend = self._backend(graph_mode=True)
                metadata = ForwardMetadata(
                    uniform_query_len=1,
                    attention_path=(
                        ab._AttentionPath.QUANT_FLASH_ATTN
                        if quant
                        else ab._AttentionPath.FLASH_ATTN
                    ),
                )
                seq_lens = torch.tensor([3, 4], dtype=torch.int32)
                backend._prepare_flash_attn_metadata(
                    metadata, seq_lens, ForwardMode.TARGET_VERIFY
                )
                buffers = (
                    metadata.seq_lens,
                    metadata.cu_seqlens_q,
                    metadata.fa_metadata,
                )
                seq_lens.copy_(torch.tensor([6, 0], dtype=torch.int32))
                backend._prepare_flash_attn_metadata(
                    metadata, seq_lens, ForwardMode.TARGET_VERIFY
                )

                self.assertEqual(seq_lens.tolist(), [6, 0])
                self.assertEqual(metadata.seq_lens.tolist(), [7, 0])
                self.assertIs(metadata.seq_lens, buffers[0])
                self.assertIs(metadata.cu_seqlens_q, buffers[1])
                self.assertIs(metadata.fa_metadata, buffers[2])
                if quant:
                    self.assertEqual(backend.quant_flash_attn_metadata.call_count, 2)
                    backend.flash_attn_metadata.assert_not_called()
                else:
                    self.assertEqual(backend.flash_attn_metadata.call_count, 2)
                    backend.quant_flash_attn_metadata.assert_not_called()


class TestForwardPagedFlashAttn(CustomTestCase):
    def test_query_padding_and_kernel_dispatch(self):
        def kernel_output(query, *args, **kwargs):
            return query.new_ones((query.shape[0], 2, 3)), None

        q = torch.ones(4, 8, dtype=torch.bfloat16)
        k = torch.ones(2, 4, 1, 4, dtype=q.dtype)
        v = torch.ones(2, 4, 1, 3, dtype=q.dtype)
        mask = torch.zeros(2, 2, dtype=torch.int8)
        scale = torch.full((1,), 127, dtype=torch.uint8)
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=2,
            tp_k_head_num=1,
            tp_v_head_num=1,
            qk_head_dim=4,
            v_head_dim=3,
            scaling=0.5,
            scheme=SimpleNamespace(
                prepare_query=lambda query, layout: (query, scale), p_scale=0.5
            ),
        )
        for quant in (False, True):
            with self.subTest(quant=quant):
                metadata = _meta(
                    block_tables=torch.zeros(4, 2, dtype=torch.int32),
                    cu_seqlens_q=torch.arange(5, dtype=torch.int32),
                    seq_lens=torch.tensor([6, 7, 9, 0], dtype=torch.int32),
                    uniform_query_len=1,
                    fa_layout_q_descale="N2TGD" if quant else None,
                    attention_path=(
                        ab._AttentionPath.QUANT_FLASH_ATTN
                        if quant
                        else ab._AttentionPath.FLASH_ATTN
                    ),
                )
                backend = _bare(
                    page_size=4,
                    forward_metadata=metadata,
                    flash_attn=MagicMock(side_effect=kernel_output),
                    quant_flash_attn=MagicMock(side_effect=kernel_output),
                    token_to_kv_pool=SimpleNamespace(
                        get_kv_scale_buffer=lambda layer_id: (scale, scale)
                    ),
                )
                active = backend.quant_flash_attn if quant else backend.flash_attn
                inactive = backend.flash_attn if quant else backend.quant_flash_attn

                output = backend._forward_paged_flash_attn(
                    q, k, v, layer, attn_mask=None, mask_mode=0
                )
                self.assertEqual(output.shape, (4, 6))
                self.assertEqual(active.call_args.args[0].shape[0], 4)
                self.assertIs(active.call_args.kwargs["seqused_kv"], metadata.seq_lens)

                output = backend._forward_paged_flash_attn(
                    q,
                    k,
                    v,
                    layer,
                    attn_mask=mask,
                    mask_mode=3,
                    num_query_tokens=3,
                    pad_to_num_tokens=4,
                )
                self.assertEqual(active.call_args.args[0].shape[0], 3)
                self.assertIs(active.call_args.kwargs["attn_mask"], mask)
                self.assertEqual(active.call_args.kwargs["mask_mode"], 3)
                self.assertTrue(torch.equal(output[:3], torch.ones_like(output[:3])))
                self.assertTrue(torch.equal(output[3:], torch.zeros_like(output[3:])))

                output = backend._forward_paged_flash_attn(
                    q,
                    k,
                    v,
                    layer,
                    attn_mask=mask,
                    mask_mode=3,
                    num_query_tokens=0,
                    pad_to_num_tokens=4,
                )
                self.assertEqual(output.dtype, torch.bfloat16)
                self.assertEqual(output.shape, (4, 6))
                self.assertEqual(torch.count_nonzero(output).item(), 0)
                self.assertEqual(active.call_count, 2)
                inactive.assert_not_called()


class TestA5ZeroRope(CustomTestCase):
    def test_caches_tensor(self):
        backend = _bare()
        ref = torch.zeros(2, 8)
        first = backend._a5_zero_rope(ref, (2, 8))
        second = backend._a5_zero_rope(ref, (2, 8))
        self.assertIs(first, second)
        self.assertEqual(first.shape, (2, 8))
        self.assertEqual(first.dtype, ref.dtype)

    def test_different_shapes_get_separate_entries(self):
        backend = _bare()
        ref = torch.zeros(2, 8)
        a = backend._a5_zero_rope(ref, (2, 8))
        b = backend._a5_zero_rope(ref, (4, 8))
        self.assertIsNot(a, b)
        self.assertEqual(b.shape, (4, 8))


class TestForwardMixed(CustomTestCase):
    def test_delegates_to_forward_extend(self):
        backend = _bare()
        q, k, v, layer, fb = (object() for _ in range(5))
        q_rope, k_rope, topk_indices, sinks = (object() for _ in range(4))
        with patch.object(backend, "forward_extend", return_value="out") as fwd:
            result = backend.forward_mixed(
                q,
                k,
                v,
                layer,
                fb,
                save_kv_cache=False,
                q_rope=q_rope,
                k_rope=k_rope,
                topk_indices=topk_indices,
                sinks=sinks,
            )
        self.assertEqual(result, "out")
        fwd.assert_called_once_with(
            q,
            k,
            v,
            layer,
            fb,
            False,
            q_rope=q_rope,
            k_rope=k_rope,
            topk_indices=topk_indices,
            sinks=sinks,
        )


class TestCpAllgatherSaveKv(CustomTestCase):
    def _args(self, is_cross=False):
        forward_batch = _forward_batch(
            out_cache_loc=torch.tensor([0, 1]),
            encoder_out_cache_loc=torch.tensor([2, 3]),
        )
        layer = _layer(is_cross_attention=is_cross)
        k = torch.zeros(2, 1, 8)
        v = torch.zeros(2, 1, 8)
        pool = MagicMock()
        return forward_batch, layer, k, v, pool

    def test_no_strategy_uses_set_kv_buffer(self):
        fb, layer, k, v, pool = self._args()
        with patch.object(ab, "get_cp_strategy", return_value=None):
            _cp_allgather_and_save_kv_npu(fb, layer, k, v, 1, pool)
        pool.set_kv_buffer.assert_called_once()
        loc = pool.set_kv_buffer.call_args.args[1]
        self.assertTrue(torch.equal(loc.loc, fb.out_cache_loc))

    def test_cp_size_one_uses_set_kv_buffer(self):
        fb, layer, k, v, pool = self._args()
        strategy = SimpleNamespace(cp_size=1, materialize_full_kv=MagicMock())
        with patch.object(ab, "get_cp_strategy", return_value=strategy):
            _cp_allgather_and_save_kv_npu(fb, layer, k, v, 1, pool)
        pool.set_kv_buffer.assert_called_once()
        strategy.materialize_full_kv.assert_not_called()

    def test_cross_attention_uses_encoder_loc(self):
        fb, layer, k, v, pool = self._args(is_cross=True)
        with patch.object(ab, "get_cp_strategy", return_value=None):
            _cp_allgather_and_save_kv_npu(fb, layer, k, v, 1, pool)
        loc = pool.set_kv_buffer.call_args.args[1]
        self.assertIsNotNone(fb.encoder_out_cache_loc)
        self.assertTrue(torch.equal(loc.loc, fb.encoder_out_cache_loc))

    def test_cp_materializes_full_kv(self):
        fb, layer, k, v, pool = self._args()
        strategy = SimpleNamespace(cp_size=2, materialize_full_kv=MagicMock())
        window_locs = {"swa": torch.tensor([0])}
        with patch.object(ab, "get_cp_strategy", return_value=strategy):
            _cp_allgather_and_save_kv_npu(
                fb, layer, k, v, 2, pool, window_locs=window_locs
            )
        strategy.materialize_full_kv.assert_called_once_with(
            fb, layer, k, v, window_locs=window_locs
        )
        pool.set_kv_buffer.assert_not_called()


class _FakeStepBackend:
    def __init__(self, model_runner=None, speculative_step_id=0):
        self.speculative_step_id = speculative_step_id
        self.needs_cpu_seq_lens = speculative_step_id % 2 == 0
        self.calls = []
        self.initialized = []

    def init_forward_metadata_out_graph(self, fb, in_capture=False):
        self.calls.append(("out_graph", id(fb), in_capture))

    def init_forward_metadata_in_graph(self, fb):
        self.calls.append(("in_graph", id(fb)))

    def init_forward_metadata(self, fb):
        self.calls.append(("init", id(fb)))

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        self.initialized.append((max_bs, max_num_tokens))


class TestMultiStepDraftBackend(CustomTestCase):
    def _make(self, steps=3):
        with patch.object(
            AscendAttnMultiStepDraftBackend, "backend_cls", _FakeStepBackend
        ):
            backend = AscendAttnMultiStepDraftBackend(
                model_runner=_model_runner(), topk=1, speculative_num_steps=steps
            )
        return backend

    def test_init_builds_per_step_backends(self):
        backend = self._make(steps=3)
        self.assertEqual(backend.topk, 1)
        self.assertEqual(len(backend.attn_backends), 3)
        self.assertEqual(
            [b.speculative_step_id for b in backend.attn_backends], [0, 1, 2]
        )
        # any(needs_cpu_seq_lens) -> steps 0 and 2 are True
        self.assertTrue(backend.needs_cpu_seq_lens)

    def test_needs_cpu_seq_lens_false(self):
        backend = self._make(steps=1)
        backend.attn_backends[0].needs_cpu_seq_lens = False
        self.assertFalse(any(b.needs_cpu_seq_lens for b in backend.attn_backends))

    def test_common_template_visits_all_but_last(self):
        backend = self._make(steps=3)
        fb = _forward_batch(spec_info=object())
        seen = []
        backend.common_template(fb, lambda i, _fb: seen.append(i))
        self.assertEqual(seen, [0, 1])

    def test_common_template_requires_spec_info(self):
        backend = self._make(steps=2)
        with self.assertRaises(AssertionError):
            backend.common_template(_forward_batch(spec_info=None), lambda i, _fb: None)

    def test_init_forward_metadata_out_graph(self):
        backend = self._make(steps=2)
        fb = _forward_batch(
            batch_size=2,
            forward_mode=ForwardMode.DECODE,
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens=torch.tensor([4, 4]),
            seq_lens_sum=8,
            seq_lens_cpu=torch.tensor([4, 4]),
            spec_info=object(),
            ragged_verify_layout=None,
        )
        backend.init_forward_metadata_out_graph(fb, in_capture=True)
        # Only the first (steps - 1) inner backends run.
        self.assertEqual(backend.attn_backends[0].calls[0][0], "out_graph")
        self.assertTrue(backend.attn_backends[0].calls[0][2])
        self.assertEqual(backend.attn_backends[1].calls, [])

    def test_init_forward_metadata_in_graph(self):
        backend = self._make(steps=2)
        fb = _forward_batch(spec_info=object())
        backend.init_forward_metadata_in_graph(fb)
        self.assertEqual(backend.attn_backends[0].calls[0], ("in_graph", id(fb)))
        self.assertEqual(backend.attn_backends[1].calls, [])

    def test_init_forward_metadata(self):
        backend = self._make(steps=2)
        fb = _forward_batch(spec_info=object())
        backend.init_forward_metadata(fb)
        self.assertEqual(backend.attn_backends[0].calls[0], ("init", id(fb)))
        self.assertEqual(backend.attn_backends[1].calls, [])

    def test_init_cuda_graph_state_propagates(self):
        backend = self._make(steps=2)
        backend.init_cuda_graph_state(max_bs=8, max_num_tokens=64)
        for b in backend.attn_backends:
            self.assertEqual(b.initialized, [(8, 64)])


class TestPrepareDsaCpMetadata(CustomTestCase):
    def _backend(self, **overrides):
        attrs = dict(use_dsa=True, forward_metadata=ForwardMetadata())
        attrs.update(overrides)
        return _bare(**attrs)

    def test_already_prepared_returns(self):
        backend = self._backend()
        fb = _forward_batch(dsa_cp_metadata_prepared=True)
        backend.prepare_dsa_cp_metadata(fb)
        self.assertIsInstance(backend.forward_metadata, ForwardMetadata)
        self.assertIsNone(backend.forward_metadata.block_tables)

    def test_not_dsa_returns(self):
        backend = self._backend(use_dsa=False)
        fb = _forward_batch(dsa_cp_metadata_prepared=False)
        backend.prepare_dsa_cp_metadata(fb)
        self.assertFalse(fb.dsa_cp_metadata_prepared)
        self.assertIsNone(backend.forward_metadata.actual_seq_lengths_q)

    def test_missing_attn_cp_metadata_returns(self):
        backend = self._backend()
        fb = _forward_batch(
            dsa_cp_metadata_prepared=False,
            attn_cp_metadata=None,
            forward_mode=ForwardMode.EXTEND,
        )
        backend.prepare_dsa_cp_metadata(fb)
        self.assertFalse(fb.dsa_cp_metadata_prepared)
        self.assertIsNone(backend.forward_metadata.actual_seq_lengths_q)

    def test_not_context_parallel_extend_returns(self):
        backend = self._backend()
        fb = _forward_batch(
            dsa_cp_metadata_prepared=False,
            attn_cp_metadata=object(),
            forward_mode=ForwardMode.DECODE,
        )
        backend.prepare_dsa_cp_metadata(fb)
        self.assertFalse(fb.dsa_cp_metadata_prepared)
        self.assertIsNone(backend.forward_metadata.actual_seq_lengths_q)

    def test_no_strategy_returns(self):
        backend = self._backend()
        fb = _forward_batch(
            dsa_cp_metadata_prepared=False,
            attn_cp_metadata=object(),
            forward_mode=ForwardMode.EXTEND,
        )
        with patch.object(ab, "get_cp_strategy", return_value=None):
            backend.prepare_dsa_cp_metadata(fb)
        self.assertFalse(fb.dsa_cp_metadata_prepared)
        self.assertIsNone(backend.forward_metadata.actual_seq_lengths_q)

    def test_strategy_size_one_returns(self):
        backend = self._backend()
        fb = _forward_batch(
            dsa_cp_metadata_prepared=False,
            attn_cp_metadata=object(),
            forward_mode=ForwardMode.EXTEND,
        )
        with patch.object(
            ab, "get_cp_strategy", return_value=SimpleNamespace(cp_size=1)
        ):
            backend.prepare_dsa_cp_metadata(fb)
        self.assertFalse(fb.dsa_cp_metadata_prepared)
        self.assertIsNone(backend.forward_metadata.actual_seq_lengths_q)

    def test_missing_positions_returns(self):
        backend = self._backend()
        fb = _forward_batch(
            dsa_cp_metadata_prepared=False,
            attn_cp_metadata=object(),
            forward_mode=ForwardMode.EXTEND,
            positions=None,
        )
        with patch.object(
            ab, "get_cp_strategy", return_value=SimpleNamespace(cp_size=2)
        ):
            backend.prepare_dsa_cp_metadata(fb)
        self.assertFalse(fb.dsa_cp_metadata_prepared)
        self.assertIsNone(backend.forward_metadata.actual_seq_lengths_q)

    def test_full_path(self):
        backend = self._backend()
        positions = torch.tensor([0, 1, 2, 3])
        fb = _forward_batch(
            dsa_cp_metadata_prepared=False,
            attn_cp_metadata=SimpleNamespace(total_seq_lens=4),
            forward_mode=ForwardMode.EXTEND,
            positions=positions,
            extend_seq_lens_cpu=[2, 2],
        )
        strategy = SimpleNamespace(
            cp_size=2,
            local_q_indices=lambda n, fwd: torch.tensor([0, 2]),
        )
        with (
            patch.object(ab, "get_cp_strategy", return_value=strategy),
            patch(
                "sglang.srt.layers.cp.padding.pad_local_rows",
                side_effect=lambda x, meta, dim: x,
            ),
        ):
            backend.prepare_dsa_cp_metadata(fb)
        self.assertTrue(getattr(fb, "dsa_cp_metadata_prepared"))
        # local rows for indices [0, 2]
        self.assertTrue(torch.equal(fb.positions, torch.tensor([0, 2])))
        fm = backend.forward_metadata
        self.assertIsInstance(fm, ForwardMetadata)
        self.assertIsNotNone(fm.actual_seq_lengths_q)
        self.assertIsNotNone(fm.actual_seq_lengths_kv)
        self.assertEqual(fm.actual_seq_lengths_q.tolist(), [1, 2])
        # KV lengths = local position + 1
        self.assertEqual(fm.actual_seq_lengths_kv.tolist(), [1, 3])


if __name__ == "__main__":
    unittest.main()
