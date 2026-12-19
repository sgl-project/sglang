"""Unit tests for packed QSA decode dispatch in QwenSparseAttnBackend."""

import builtins
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_backend_module
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mem_cache_utils import routed
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed tensor reporting ``is_cuda=True`` to test CUDA dispatch on CPU."""

    @staticmethod
    def __new__(cls, data: torch.Tensor):
        return torch.Tensor._make_subclass(cls, data, require_grad=False)

    @property
    def is_cuda(self) -> bool:
        return True


def _make_import_blocker(blocked_root: str):
    real_import = builtins.__import__

    def _blocked_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == blocked_root or name.startswith(f"{blocked_root}."):
            raise ImportError(f"blocked import of {name}")
        return real_import(name, globals, locals, fromlist, level)

    return _blocked_import


def _make_decode_case(
    *,
    batch: int = 2,
    topk: int = 4,
    num_q_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 16,
):
    k_cache = torch.zeros((64, num_kv_heads, head_dim), dtype=torch.bfloat16)
    v_cache = torch.zeros_like(k_cache)
    req_to_token = torch.arange(4 * 16, dtype=torch.int32).reshape(4, 16)

    class _Pool:
        def get_key_buffer(self, layer_id):
            return k_cache

        def get_value_buffer(self, layer_id):
            return v_cache

    backend = QwenSparseAttnBackend()
    backend.token_to_kv_pool = routed(_Pool())
    backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
    backend._cuda_graph_max_tokens = 8

    seq_lens = torch.tensor([2, 4][:batch], dtype=torch.int32)
    metadata = SimpleNamespace(
        is_cuda_graph=False,
        sequence_lengths=seq_lens,
        row_req_pool_indices=None,
        topk_valid_counts=None,
        fa2_cu_seqlens_k=None,
        fa2_cu_seqlens_q=None,
    )
    backend._resolve_metadata = lambda _batch: metadata
    backend._expand_block_indices = lambda indices, _meta: indices
    backend._fp4_kv = lambda _layer_id: None
    backend._get_fa2_scratch = (
        lambda capacity, kv_heads, dim, dtype, device, in_graph=False: (
            torch.zeros((capacity, kv_heads, dim), dtype=dtype),
            torch.zeros((capacity, kv_heads, dim), dtype=dtype),
        )
    )

    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=num_q_heads,
        head_dim=head_dim,
        scaling=head_dim**-0.5,
    )
    q = _FakeCudaTensor(
        torch.randn(batch, num_q_heads, head_dim, dtype=torch.bfloat16)
    )
    topk_indices = torch.tensor(
        [[0, 1, -1, -1], [0, 1, 2, 3]][:batch], dtype=torch.int32
    )
    forward_batch = SimpleNamespace(
        req_pool_indices=torch.arange(batch, dtype=torch.int32),
    )
    return SimpleNamespace(
        backend=backend,
        layer=layer,
        q=q,
        topk_indices=topk_indices,
        forward_batch=forward_batch,
        valid_counts=seq_lens,
    )


class TestQSAPackedDecodeDispatch(CustomTestCase):
    def setUp(self):
        super().setUp()
        qsa_backend_module._use_triton_packed_decode.cache_clear()

    def tearDown(self):
        qsa_backend_module._use_triton_packed_decode.cache_clear()
        super().tearDown()

    def test_use_triton_packed_decode_on_hip(self):
        with (
            patch.object(qsa_backend_module, "is_hip", return_value=True),
            patch.object(qsa_backend_module, "get_device_sm", return_value=0),
        ):
            self.assertTrue(qsa_backend_module._use_triton_packed_decode())

    def test_use_triton_packed_decode_on_pre_hopper_without_flash_attn(self):
        for sm in (80, 86, 89):
            with self.subTest(sm=sm):
                qsa_backend_module._use_triton_packed_decode.cache_clear()
                with (
                    patch.object(qsa_backend_module, "is_hip", return_value=False),
                    patch.object(qsa_backend_module, "get_device_sm", return_value=sm),
                    patch.object(
                        builtins,
                        "__import__",
                        side_effect=_make_import_blocker("flash_attn"),
                    ),
                ):
                    self.assertTrue(qsa_backend_module._use_triton_packed_decode())

    def test_use_triton_packed_decode_on_pre_hopper_with_flash_attn(self):
        fake_fa = SimpleNamespace(flash_attn_varlen_func=Mock())
        for sm in (80, 86, 89):
            with self.subTest(sm=sm):
                qsa_backend_module._use_triton_packed_decode.cache_clear()
                with (
                    patch.object(qsa_backend_module, "is_hip", return_value=False),
                    patch.object(qsa_backend_module, "get_device_sm", return_value=sm),
                    patch.dict("sys.modules", {"flash_attn": fake_fa}),
                ):
                    self.assertFalse(qsa_backend_module._use_triton_packed_decode())

    def test_use_triton_packed_decode_on_hopper_and_blackwell(self):
        for sm in (90, 100, 120, 121):
            with self.subTest(sm=sm):
                qsa_backend_module._use_triton_packed_decode.cache_clear()
                with (
                    patch.object(qsa_backend_module, "is_hip", return_value=False),
                    patch.object(qsa_backend_module, "get_device_sm", return_value=sm),
                    patch.object(
                        builtins,
                        "__import__",
                        side_effect=_make_import_blocker("flash_attn"),
                    ),
                ):
                    self.assertFalse(qsa_backend_module._use_triton_packed_decode())

    def test_forward_paged_attention_uses_triton_on_sm89_without_flash_attn(self):
        case = _make_decode_case(batch=2, topk=4)
        captured = {}

        def fake_cu_seqlens(
            sequence_lens, topk_indices, valid_counts, cu_seqlens_k, batch, topk
        ):
            valid_counts.copy_(case.valid_counts)
            cu_seqlens_k[0] = 0
            cu_seqlens_k[1] = 2
            cu_seqlens_k[2] = 6

        def fake_triton(
            q, packed_k, packed_v, relative_indices, cu_q, cu_k, valid_counts, scale
        ):
            captured["relative_indices"] = relative_indices.tolist()
            captured["valid_counts"] = valid_counts.tolist()
            captured["cu_k"] = cu_k.tolist()
            return torch.ones_like(q)

        resolve_varlen = Mock(
            side_effect=AssertionError("FA2/FA4 varlen fallback must not run")
        )
        with (
            patch.object(qsa_backend_module, "_is_npu", False),
            patch.object(
                qsa_backend_module, "_sm120_fp4_sparse_decode", return_value=False
            ),
            patch.object(
                qsa_backend_module, "_resolve_trtllm_sparse_decode", return_value=None
            ),
            patch.object(
                qsa_backend_module, "_resolve_flydsl_sparse_decode", return_value=None
            ),
            patch.object(
                qsa_backend_module, "_resolve_fa3_sparse_decode", return_value=None
            ),
            patch.object(qsa_backend_module, "is_hip", return_value=False),
            patch.object(qsa_backend_module, "get_device_sm", return_value=89),
            patch.object(
                builtins,
                "__import__",
                side_effect=_make_import_blocker("flash_attn"),
            ),
            patch.object(
                qsa_backend_module, "qwen_sparse_fa2_cu_seqlens_triton", fake_cu_seqlens
            ),
            patch.object(
                qsa_backend_module, "qwen_sparse_kv_extraction_compact_triton", Mock()
            ),
            patch.object(
                qsa_backend_module, "sparse_gqa_packed_decode_triton", fake_triton
            ),
            patch.object(
                qsa_backend_module, "_resolve_flash_attn_varlen_func", resolve_varlen
            ),
        ):
            out = case.backend._forward_paged_attention(
                case.q, case.layer, case.forward_batch, case.topk_indices
            )

        resolve_varlen.assert_not_called()
        self.assertEqual(tuple(out.shape), (2, 4 * 16))
        self.assertEqual(captured["relative_indices"], [[0, 1, -1, -1], [0, 1, 2, 3]])
        self.assertEqual(captured["valid_counts"], [2, 4])
        self.assertEqual(captured["cu_k"], [0, 2, 6])

    def test_forward_paged_attention_uses_varlen_when_flash_attn_available(self):
        case = _make_decode_case(batch=2, topk=4)
        fake_varlen = Mock(return_value=torch.zeros_like(case.q))
        triton_mock = Mock(
            side_effect=AssertionError("Triton packed decode must not run")
        )
        fake_fa = SimpleNamespace(flash_attn_varlen_func=fake_varlen)

        with (
            patch.object(qsa_backend_module, "_is_npu", False),
            patch.object(
                qsa_backend_module, "_sm120_fp4_sparse_decode", return_value=False
            ),
            patch.object(
                qsa_backend_module, "_resolve_trtllm_sparse_decode", return_value=None
            ),
            patch.object(
                qsa_backend_module, "_resolve_flydsl_sparse_decode", return_value=None
            ),
            patch.object(
                qsa_backend_module, "_resolve_fa3_sparse_decode", return_value=None
            ),
            patch.object(qsa_backend_module, "is_hip", return_value=False),
            patch.object(qsa_backend_module, "get_device_sm", return_value=89),
            patch.dict("sys.modules", {"flash_attn": fake_fa}),
            patch.object(
                qsa_backend_module, "qwen_sparse_fa2_cu_seqlens_triton", Mock()
            ),
            patch.object(
                qsa_backend_module, "qwen_sparse_kv_extraction_compact_triton", Mock()
            ),
            patch.object(
                qsa_backend_module, "sparse_gqa_packed_decode_triton", triton_mock
            ),
            patch.object(
                qsa_backend_module,
                "_resolve_flash_attn_varlen_func",
                return_value=fake_varlen,
            ),
        ):
            out = case.backend._forward_paged_attention(
                case.q, case.layer, case.forward_batch, case.topk_indices
            )

        triton_mock.assert_not_called()
        fake_varlen.assert_called_once()
        self.assertEqual(tuple(out.shape), (2, 4 * 16))


if __name__ == "__main__":
    unittest.main()
