"""Unit tests for forward_fused_sparse_kv_offload."""

import importlib.machinery
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

# Imported before the torch_npu stub: transformers probes find_spec("torch_npu").
import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=4, suite="extra-a-test-npu")

_torch_npu = types.ModuleType("torch_npu")
_torch_npu.__spec__ = importlib.machinery.ModuleSpec("torch_npu", None)
_torch_npu.npu_sparse_flash_attention = MagicMock()

maybe_stub_modules(
    "sgl_kernel_npu",
    modules={"torch_npu": _torch_npu},
)

from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload import (  # noqa: E402
    fused_attention as mod,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402


def _make_backend_and_layer(layer_id=0, start_layer=0, layer_num=2, graph_mode=False):
    manager = SimpleNamespace(
        start_layer=start_layer,
        layer_num=layer_num,
        prepare_offload_rows=MagicMock(return_value=(torch.tensor([0, 1]), None)),
        offload_v2=MagicMock(return_value="cur_inputs"),
        copy_sfa_attention=MagicMock(),
        lim_adapter=SimpleNamespace(commit_forward=MagicMock()),
        prepare_forward_kv_plan=MagicMock(return_value="prefill_plan"),
        get_forward_kv=MagicMock(),
    )
    metadata = SimpleNamespace(
        sparse_kv_offload_rows=None,
        sparse_kv_lim_plan=SimpleNamespace(query_width=1),
        actual_seq_lengths_q=None,
        actual_seq_lengths_kv=None,
        sparse_kv_fused_prefill_plan=None,
    )
    backend = SimpleNamespace(
        sparse_kv_manager=manager,
        forward_metadata=metadata,
        kv_lora_rank=8,
        qk_rope_head_dim=4,
        graph_mode=graph_mode,
        do_cp_balance_attn=MagicMock(return_value="cp_out"),
    )
    layer = SimpleNamespace(
        layer_id=layer_id,
        tp_q_head_num=2,
        tp_k_head_num=1,
        scaling=0.5,
    )
    return backend, layer, manager, metadata


class TestForwardFusedSparseKVOffload(CustomTestCase):
    def test_empty_query_returns_empty(self):
        backend, layer, manager, _ = _make_backend_and_layer()
        q = torch.empty(0, 16)
        k = torch.empty(0, 8)
        v = torch.empty(0, 8)
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE, batch_size=0)
        out = mod.forward_fused_sparse_kv_offload(backend, q, k, v, layer, batch)
        self.assertEqual(tuple(out.shape), (0, 16))
        manager.offload_v2.assert_not_called()

    def test_decode_non_last_and_last_layer_with_padding(self):
        backend, layer, manager, metadata = _make_backend_and_layer(
            layer_id=0, start_layer=0, layer_num=2
        )
        # Non-last layer preserves offload_rows and does not commit.
        q = torch.randn(3, 16)
        k = torch.randn(2, 8)
        k_rope = torch.randn(2, 4)
        raw_out = torch.ones(2, 16)
        manager.copy_sfa_attention.return_value = raw_out
        batch = SimpleNamespace(forward_mode=ForwardMode.DECODE, batch_size=2)

        out = mod.forward_fused_sparse_kv_offload(
            backend, q, k, k, layer, batch, q_rope=torch.randn(3, 8), k_rope=k_rope
        )
        manager.prepare_offload_rows.assert_called_once_with(2, batch)
        self.assertIsNotNone(metadata.sparse_kv_offload_rows)
        manager.lim_adapter.commit_forward.assert_not_called()
        self.assertEqual(tuple(out.shape), (3, 16))
        self.assertTrue(torch.all(out[:2] == 1))
        self.assertTrue(torch.all(out[2:] == 0))

        # Last layer reuses matching offload_rows, commits LIM, and clears metadata.
        layer.layer_id = 1
        manager.prepare_offload_rows.reset_mock()
        q2 = torch.randn(2, 16)
        out2 = mod.forward_fused_sparse_kv_offload(
            backend, q2, k, k, layer, batch, q_rope=torch.randn(2, 8), k_rope=k_rope
        )
        manager.prepare_offload_rows.assert_not_called()
        manager.lim_adapter.commit_forward.assert_called_once_with(2)
        self.assertIsNone(metadata.sparse_kv_offload_rows)
        self.assertIsNone(metadata.sparse_kv_lim_plan)
        self.assertIs(out2, raw_out)

    def test_prefill_cp_and_standard_paths(self):
        # CP prefill path delegates to backend.do_cp_balance_attn.
        backend, layer, manager, _ = _make_backend_and_layer(
            layer_id=0, start_layer=0, layer_num=1
        )
        q = torch.randn(2, 2, 8)
        k = torch.randn(2, 8)
        q_rope = torch.randn(2, 2, 4)
        k_rope = torch.randn(2, 4)
        topk = torch.zeros(2, 4, dtype=torch.int32)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens=torch.tensor([2], dtype=torch.int32),
            seq_lens=torch.tensor([2], dtype=torch.int32),
            attn_cp_metadata=object(),
        )
        with patch.object(mod, "is_dsa_enable_prefill_cp", return_value=True):
            out = mod.forward_fused_sparse_kv_offload(
                backend,
                q,
                k,
                k,
                layer,
                batch,
                q_rope=q_rope,
                k_rope=k_rope,
                topk_indices=topk,
            )
        self.assertEqual(out, "cp_out")
        backend.do_cp_balance_attn.assert_called_once()

        # Standard prefill path builds prefill plan and calls npu_sparse_flash_attention.
        _torch_npu.npu_sparse_flash_attention.reset_mock()
        _torch_npu.npu_sparse_flash_attention.return_value = ("sfa_out", None, None)
        manager.get_forward_kv.return_value = (
            torch.zeros(2, 1, 8),
            torch.zeros(2, 1, 4),
        )
        batch.attn_cp_metadata = None
        with patch.object(mod, "is_dsa_enable_prefill_cp", return_value=False):
            out2 = mod.forward_fused_sparse_kv_offload(
                backend,
                q,
                k,
                k,
                layer,
                batch,
                q_rope=q_rope,
                k_rope=k_rope,
                topk_indices=topk,
            )
        self.assertEqual(out2, "sfa_out")
        self.assertEqual(
            backend.forward_metadata.sparse_kv_fused_prefill_plan, "prefill_plan"
        )
        _, kwargs = _torch_npu.npu_sparse_flash_attention.call_args
        self.assertEqual(kwargs["sparse_indices"].ndim, 3)


if __name__ == "__main__":
    unittest.main()
