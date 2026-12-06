"""Unit tests for DeepseekV4AscendAttnBackend CP metadata and sparse forward paths."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention import (  # noqa: E402
    ascend_dsv4_backend as mod,
)
from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (  # noqa: E402
    DeepseekV4AscendAttnBackend,
)

_TOKENS = 4
_HEADS = 1
_DIM = 4
_UNSET = object()


def _mode(*, cp_extend=True, target_verify=False):
    return type(
        "_Mode",
        (),
        {
            "is_context_parallel_extend": lambda self: cp_extend,
            "is_target_verify": lambda self: target_verify,
        },
    )()


def _forward_metadata():
    fm = SimpleNamespace(
        actual_seq_lengths_q=torch.arange(1, _TOKENS + 1, dtype=torch.int32),
        actual_seq_lengths_q_pa=torch.arange(0, _TOKENS + 1, dtype=torch.int32),
        actual_seq_lengths_kv=torch.full((2,), 4, dtype=torch.int32),
        block_tables=torch.zeros(2, 3, dtype=torch.int32),
        swa_page_table=torch.zeros(2, 3, dtype=torch.int32),
        c4_page_table=torch.zeros(2, 2, dtype=torch.int32),
        c128_page_table=None,
        c4_state_page_table=None,
        kernel_metadata={"c1a_metadata": object()},
        c4_topk_indices=None,
        positions_cmp_padding_c4=None,
        positions_cmp_padding_c128=None,
        ori_mask_mode=4,
        ori_win_left=3,
        ori_win_right=0,
        ori_sparse_indices=None,
        ori_topk_length=None,
    )
    return fm


class _Strategy:
    """CP strategy: keep the first and third global rows."""

    cp_size = 2

    def local_q_indices(self, num_tokens, forward_batch):
        return torch.tensor([0, 2], dtype=torch.long)


def _backend(**attrs):
    backend = object.__new__(DeepseekV4AscendAttnBackend)
    backend.forward_metadata = _forward_metadata()
    backend._dsv4_has_c4 = True
    backend._dsv4_has_c128 = False
    backend._dsv4_index_topk = 2
    backend._dsv4_sliding_window_size = 4
    backend._kernel_metadata_from_parts = MagicMock(return_value={"c1a": 1})
    for key, value in attrs.items():
        setattr(backend, key, value)
    return backend


def _forward_batch(*, positions=None, extend_lens=(2, 2), total_seq_lens=4) -> Any:
    return SimpleNamespace(
        forward_mode=_mode(),
        attn_cp_metadata=SimpleNamespace(total_seq_lens=total_seq_lens),
        positions=positions,
        extend_seq_lens_cpu=list(extend_lens),
        out_cache_loc=torch.arange(_TOKENS, dtype=torch.int64),
    )


class TestPrepareDsv4CpMetadata(CustomTestCase):
    def _run(self, backend, batch, strategy=_UNSET):
        if strategy is _UNSET:
            strategy = _Strategy()
        with (
            patch.object(mod, "get_cp_strategy", return_value=strategy),
            patch(
                "sglang.srt.layers.cp.padding.pad_local_rows",
                side_effect=lambda positions, meta, dim=0: positions,
            ),
        ):
            backend.prepare_dsv4_cp_metadata(batch)
        return batch

    def test_selects_local_rows_and_records_metadata(self):
        backend = _backend()
        positions = torch.arange(_TOKENS, dtype=torch.int64)
        batch = self._run(backend, _forward_batch(positions=positions))

        fm = backend.forward_metadata
        self.assertEqual(tuple(fm.block_tables.shape), (2, 3))
        self.assertEqual(tuple(fm.swa_page_table.shape), (2, 3))
        self.assertEqual(tuple(fm.c4_page_table.shape), (2, 2))
        self.assertEqual(fm.actual_seq_lengths_q.tolist(), [1, 2])
        self.assertEqual(fm.actual_seq_lengths_q_pa.tolist(), [0, 1, 2])
        self.assertEqual(tuple(fm.c4_topk_indices.shape), (2, 2))
        self.assertTrue(fm.c4_topk_indices.eq(-1).all().item())
        self.assertTrue(batch.dsv4_cp_metadata_prepared)
        self.assertTrue(torch.equal(batch.dsv4_cp_local_positions, positions[[0, 2]]))

    def test_empty_local_selection_keeps_empty_tables(self):
        class _EmptyStrategy(_Strategy):
            def local_q_indices(self, num_tokens, forward_batch):
                return torch.zeros(0, dtype=torch.long)

        backend = _backend()
        batch = self._run(
            backend,
            _forward_batch(positions=torch.arange(_TOKENS)),
            strategy=_EmptyStrategy(),
        )

        self.assertEqual(tuple(backend.forward_metadata.block_tables.shape), (0, 3))
        self.assertTrue(batch.dsv4_cp_metadata_prepared)

    def test_short_circuits(self):
        backend = _backend()
        batch = _forward_batch(positions=torch.arange(_TOKENS))
        batch.dsv4_cp_metadata_prepared = True
        self._run(backend, batch)
        self.assertFalse(hasattr(backend.forward_metadata, "dsv4_cp_full_fields"))

        backend = _backend()
        batch = _forward_batch(positions=torch.arange(_TOKENS))
        batch.attn_cp_metadata = None
        self._run(backend, batch)
        self.assertFalse(hasattr(backend.forward_metadata, "dsv4_cp_full_fields"))

        backend = _backend()
        batch = _forward_batch(positions=torch.arange(_TOKENS))
        batch.forward_mode = _mode(cp_extend=False)
        self._run(backend, batch)
        self.assertFalse(hasattr(backend.forward_metadata, "dsv4_cp_full_fields"))

        backend = _backend()
        batch = _forward_batch(positions=torch.arange(_TOKENS))
        batch.forward_mode = _mode(target_verify=True)
        self._run(backend, batch)
        self.assertFalse(hasattr(backend.forward_metadata, "dsv4_cp_full_fields"))

        backend = _backend()
        batch = _forward_batch(positions=torch.arange(_TOKENS))
        self._run(backend, batch, strategy=None)
        self.assertFalse(hasattr(backend.forward_metadata, "dsv4_cp_full_fields"))

        backend = _backend()
        self._run(backend, _forward_batch(positions=None))
        self.assertFalse(hasattr(backend.forward_metadata, "dsv4_cp_full_fields"))


class TestForwardSwa(CustomTestCase):
    def test_runs_sparse_attention_on_the_swa_buffer(self):
        backend = _backend()
        backend.token_to_kv_pool = SimpleNamespace(
            get_swa_buffer=MagicMock(return_value=_zeros_kv())
        )
        attn_op = MagicMock(return_value=("out", None))
        layer: Any = SimpleNamespace(layer_id=0, scaling=0.125)

        with patch.object(mod, "_sparse_attn_ops", return_value=(None, attn_op)):
            out = backend._forward_swa(
                q=torch.zeros(_TOKENS, _HEADS, _DIM, dtype=torch.bfloat16),
                layer=layer,
                forward_batch=_forward_batch(),
                attn_sink=None,
            )

        self.assertEqual(out, "out")
        kwargs = attn_op.call_args.kwargs
        self.assertEqual(kwargs["cmp_ratio"], 1)
        self.assertEqual(
            kwargs["ori_mask_mode"],
            backend.forward_metadata.ori_mask_mode,
        )
        self.assertEqual(kwargs["softmax_scale"], 0.125)
        self.assertNotIn("ori_sparse_indices", kwargs)

    def test_sparse_indices_are_forwarded(self):
        backend = _backend()
        backend.token_to_kv_pool = SimpleNamespace(
            get_swa_buffer=MagicMock(return_value=_zeros_kv())
        )
        metadata = backend.forward_metadata
        metadata.ori_sparse_indices = torch.zeros(_TOKENS, 2, dtype=torch.int32)
        metadata.ori_topk_length = 2
        attn_op = MagicMock(return_value=("out", None))
        layer: Any = SimpleNamespace(layer_id=1, scaling=0.125)

        with patch.object(mod, "_sparse_attn_ops", return_value=(None, attn_op)):
            backend._forward_swa(
                q=torch.zeros(_TOKENS, _HEADS, _DIM, dtype=torch.bfloat16),
                layer=layer,
                forward_batch=_forward_batch(),
                attn_sink=None,
            )

        kwargs = attn_op.call_args.kwargs
        self.assertEqual(kwargs["ori_topk_length"], 2)
        self.assertIn("ori_sparse_indices", kwargs)


def _zeros_kv():
    return torch.zeros(2, 8, _HEADS, _DIM, dtype=torch.bfloat16)


class TestForwardCompressed(CustomTestCase):
    def _backend(self, metadata=True, cmp_kv=True):
        backend = _backend()
        backend._dsv4_has_c128 = True
        backend.token_to_kv_pool = SimpleNamespace(
            get_swa_buffer=MagicMock(return_value=_zeros_kv()),
            get_compress_buffer=MagicMock(
                return_value=(
                    torch.zeros(2, 2, _HEADS, _DIM, dtype=torch.bfloat16)
                    if cmp_kv
                    else None
                )
            ),
            c128_kv_pool=SimpleNamespace(kernel_page_size=2),
        )
        fm = backend.forward_metadata
        if metadata:
            fm.kernel_metadata["c4a_metadata"] = "c4-metadata"
        # C4 attends through the indexer top-k.
        fm.c4_topk_indices = torch.zeros(_TOKENS, 2, dtype=torch.int32)
        return backend

    def test_runs_compressed_attention(self):
        backend = self._backend()
        attn_op = MagicMock(return_value=("out", None))
        layer: Any = SimpleNamespace(layer_id=0, scaling=0.125)

        with patch.object(mod, "_sparse_attn_ops", return_value=(None, attn_op)):
            out = backend._forward_compressed(
                q=torch.zeros(_TOKENS, _HEADS, _DIM, dtype=torch.bfloat16),
                layer=layer,
                forward_batch=_forward_batch(),
                attn_sink=None,
                compress_ratio=4,
            )

        self.assertEqual(out, "out")
        kwargs = attn_op.call_args.kwargs
        self.assertEqual(kwargs["cmp_ratio"], 4)
        self.assertEqual(kwargs["cmp_mask_mode"], 3)
        self.assertEqual(kwargs["metadata"], "c4-metadata")
        # C4 compresses by 4, so the compressed page size is a quarter.
        self.assertEqual(kwargs["cmp_kv"].shape[1], 2)
        self.assertEqual(kwargs["ori_win_left"], backend._dsv4_sliding_window_size - 1)
        self.assertEqual(tuple(kwargs["cmp_sparse_indices"].shape), (_TOKENS, 1, 2))

    def test_missing_metadata_raises(self):
        backend = self._backend(metadata=False)
        with self.assertRaisesRegex(RuntimeError, "missing"):
            backend._forward_compressed(
                q=torch.zeros(_TOKENS, _HEADS, _DIM, dtype=torch.bfloat16),
                layer=SimpleNamespace(layer_id=0, scaling=0.125),
                forward_batch=_forward_batch(),
                attn_sink=None,
                compress_ratio=4,
            )

    def test_mismatched_page_size_raises(self):
        backend = self._backend()
        backend.token_to_kv_pool.get_compress_buffer = MagicMock(
            return_value=torch.zeros(2, 4, _HEADS, _DIM, dtype=torch.bfloat16)
        )
        with self.assertRaisesRegex(AssertionError, "page_size"):
            backend._forward_compressed(
                q=torch.zeros(_TOKENS, _HEADS, _DIM, dtype=torch.bfloat16),
                layer=SimpleNamespace(layer_id=0, scaling=0.125),
                forward_batch=_forward_batch(),
                attn_sink=None,
                compress_ratio=4,
            )


if __name__ == "__main__":
    unittest.main()
