"""Unit tests for sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.attention."""

import importlib.machinery
import types
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

# Imported before the torch_npu stub: transformers probes find_spec("torch_npu").
import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

_torch_npu = types.ModuleType("torch_npu")
_torch_npu.__spec__ = importlib.machinery.ModuleSpec("torch_npu", None)
_torch_npu.npu_sparse_flash_attention = MagicMock()

maybe_stub_modules(
    "sgl_kernel_npu",
    modules={"torch_npu": _torch_npu},
)

from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload import (  # noqa: E402
    attention as mod,
)


class TestHelpers(CustomTestCase):
    def test_manager_required(self):
        with self.assertRaisesRegex(RuntimeError, "not initialized"):
            mod._get_sparse_kv_manager(SimpleNamespace(sparse_kv_manager=None))
        manager = object()
        self.assertIs(
            mod._get_sparse_kv_manager(SimpleNamespace(sparse_kv_manager=manager)),
            manager,
        )

    def test_expand_indices(self):
        topk = torch.zeros(3, 5, dtype=torch.int32)
        self.assertEqual(mod._expand_dsa_sparse_indices(topk).shape, (3, 1, 5))
        topk3 = torch.zeros(3, 1, 5, dtype=torch.int32)
        self.assertIs(mod._expand_dsa_sparse_indices(topk3), topk3)

    def test_requires_rope_and_topk(self):
        with self.assertRaisesRegex(ValueError, "requires q_rope"):
            mod.forward_sparsity_driven_kv_offload(
                MagicMock(),
                None,
                None,
                None,
                None,
                None,
            )


class _Mode:
    def __init__(self, *, prefill=False, decode=False, draft=False, verify=False):
        self._prefill = prefill
        self._decode = decode
        self._draft = draft
        self._verify = verify

    def is_extend_without_speculative(self):
        return self._prefill

    def is_decode(self):
        return self._decode

    def is_draft_extend_v2(self):
        return self._draft

    def is_target_verify(self):
        return self._verify


def _common(**overrides) -> dict[str, Any]:
    backend = SimpleNamespace(
        device=torch.device("cpu"),
        kv_lora_rank=4,
        qk_rope_head_dim=2,
        sparse_kv_manager=MagicMock(),
        forward_metadata=SimpleNamespace(
            actual_seq_lengths_q=None,
            actual_seq_lengths_kv=None,
            seq_lens_cpu_int=None,
            seq_lens=torch.tensor([4], dtype=torch.int32),
        ),
        speculative_num_draft_tokens=1,
    )
    layer = SimpleNamespace(scaling=0.5, tp_k_head_num=1, tp_q_head_num=2)
    values = dict(
        backend=backend,
        q=torch.zeros(1, 2, 4),
        k=torch.zeros(1, 1, 4),
        v=None,
        layer=layer,
        forward_batch=SimpleNamespace(
            forward_mode=_Mode(prefill=True),
            extend_seq_lens=torch.tensor([4], dtype=torch.int32),
            seq_lens=torch.tensor([4], dtype=torch.int32),
            attn_cp_metadata=None,
            batch_size=1,
        ),
        save_kv_cache=False,
        q_rope=torch.zeros(1, 2, 2),
        k_rope=torch.zeros(1, 1, 2),
        topk_indices=torch.zeros(1, 2, dtype=torch.int32),
    )
    values.update(overrides)
    return values


class TestPrefillPath(CustomTestCase):
    def test_prefill_uses_manager_kv(self):
        kwargs = _common()
        kwargs["backend"].sparse_kv_manager.get_forward_kv.return_value = (
            "k_nope",
            "k_pe",
        )
        fake_npu = SimpleNamespace(
            npu_sparse_flash_attention=MagicMock(return_value=("attn_out", None, None)),
            current_stream=MagicMock(return_value="stream"),
        )
        with (
            patch.object(mod, "torch_npu", fake_npu),
            patch.object(
                torch,
                "npu",
                SimpleNamespace(current_stream=MagicMock(return_value="stream")),
                create=True,
            ),
            patch.object(mod, "is_dsa_enable_prefill_cp", return_value=False),
            patch.object(mod, "_wait_stream_event"),
        ):
            out = mod.forward_sparsity_driven_kv_offload(**kwargs)
        self.assertEqual(out, "attn_out")
        call = fake_npu.npu_sparse_flash_attention.call_args.kwargs
        self.assertEqual(call["layout_query"], "TND")
        self.assertEqual(call["sparse_mode"], 3)
        self.assertIs(call["query"], kwargs["q"])


class TestDecodePath(CustomTestCase):
    def test_decode_compacts_selected_kv(self):
        kwargs = _common(topk_indices=torch.tensor([[0, -1]], dtype=torch.int32))
        kwargs["forward_batch"].forward_mode = _Mode(decode=True)
        manager = kwargs["backend"].sparse_kv_manager
        manager.sparse_context_len = 2
        manager.hit_done = object()
        manager.miss_done = object()
        manager.refill_done = object()
        manager.slot_map_done = object()
        attn_out = torch.zeros(1, 1, 2, 4)
        fake_npu = SimpleNamespace(
            npu_sparse_flash_attention=MagicMock(return_value=(attn_out,)),
            current_stream=MagicMock(return_value="stream"),
        )
        with (
            patch.object(mod, "torch_npu", fake_npu),
            patch.object(
                torch,
                "npu",
                SimpleNamespace(current_stream=MagicMock(return_value="stream")),
                create=True,
            ),
            patch.object(mod, "_wait_stream_event") as wait,
        ):
            out = mod.forward_sparsity_driven_kv_offload(**kwargs)
        self.assertEqual(out.shape, (1, 8))
        manager.materialize_selected_kv.assert_called_once()
        self.assertEqual(wait.call_count, 4)
        call = fake_npu.npu_sparse_flash_attention.call_args.kwargs
        self.assertEqual(call["layout_query"], "BSND")
        self.assertEqual(call["sparse_mode"], 0)

    def test_decode_rejects_topk_beyond_capacity(self):
        kwargs = _common()
        kwargs["forward_batch"].forward_mode = _Mode(decode=True)
        kwargs["backend"].sparse_kv_manager.sparse_context_len = 1
        with (
            patch.object(
                torch,
                "npu",
                SimpleNamespace(current_stream=MagicMock()),
                create=True,
            ),
            patch.object(
                mod,
                "torch_npu",
                SimpleNamespace(npu_sparse_flash_attention=MagicMock()),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "exceeds sparse KV"):
                mod.forward_sparsity_driven_kv_offload(**kwargs)


if __name__ == "__main__":
    unittest.main()
