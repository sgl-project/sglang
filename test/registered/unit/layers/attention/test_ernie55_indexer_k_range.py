"""ERNIE 5.5 Flash MLA layers: the DSA indexer's key range agrees with its top-k lengths."""

import dataclasses
import unittest
from types import SimpleNamespace
from typing import Optional, Tuple
from unittest import mock

import torch

from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.attention.ernie55_backend import Ernie5_5MlaAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

WINDOW = 128
# Rows shorter than the window, a cold prefill and an extend over a cached prefix.
SEQ_LENS, EXTEND_LENS = [10, 300, 400], [3, 300, 50]


@dataclasses.dataclass(frozen=True)
class _AttnMetadata:
    dsa_seqlens_expanded: torch.Tensor
    indexer_k_start_end: Optional[Tuple[torch.Tensor, torch.Tensor]]


@dataclasses.dataclass(frozen=True)
class _IndexerMetadata:
    attn_metadata: _AttnMetadata


def _dsa_indexer_metadata() -> _IndexerMetadata:
    """The generic DSA prefill metadata: each row's causal key count, and its key range."""
    base = object.__new__(DeepseekSparseAttnBackend)
    base.device, base.dsa_fp4_index_k = torch.device("cpu"), False
    forward_batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        batch_size=len(SEQ_LENS),
        seq_lens_cpu=torch.tensor(SEQ_LENS),
        extend_seq_lens_cpu=EXTEND_LENS,
    )
    k_range, _, _ = base._cal_indexer_k_start_end(forward_batch)
    seqlens_expanded = torch.cat(
        [
            torch.arange(seq - ext + 1, seq + 1, dtype=torch.int32)
            for seq, ext in zip(SEQ_LENS, EXTEND_LENS)
        ]
    )
    return _IndexerMetadata(_AttnMetadata(seqlens_expanded, k_range))


class TestErnieIndexerKeyRange(CustomTestCase):
    """The indexer may pick only keys before the trailing window: append_window_to_topk
    adds the window itself, so a window key in the top-k would be attended twice."""

    def _ernie_indexer_metadata(self, read_rows: Optional[torch.Tensor] = None):
        backend = object.__new__(Ernie5_5MlaAttnBackend)
        backend.window, backend._read_rows = WINDOW, read_rows
        with mock.patch.object(
            DeepseekSparseAttnBackend,
            "get_indexer_metadata",
            return_value=_dsa_indexer_metadata(),
        ):
            return backend.get_indexer_metadata(0, None).attn_metadata

    def test_range_stops_before_the_window(self):
        attn = self._ernie_indexer_metadata()
        ks, ke = attn.indexer_k_start_end
        causal = _dsa_indexer_metadata().attn_metadata.dsa_seqlens_expanded
        torch.testing.assert_close(ke - ks, (causal - WINDOW).clamp(0))
        torch.testing.assert_close(ke - ks, attn.dsa_seqlens_expanded)

    def test_unread_rows_get_an_empty_range(self):
        rows = sum(EXTEND_LENS)
        read = torch.zeros(rows, dtype=torch.bool)
        read[torch.tensor(EXTEND_LENS).cumsum(0) - 1] = True
        attn = self._ernie_indexer_metadata(read)
        ks, ke = attn.indexer_k_start_end
        torch.testing.assert_close(ke - ks, attn.dsa_seqlens_expanded)
        self.assertTrue(bool((ke[~read] == ks[~read]).all()))


if __name__ == "__main__":
    unittest.main()
