"""Routed-experts forcing replaces the V4.1 prefill indexer's selection of the
forced rows before the attention and the capture read it."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups import deepseek_v4_hook
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.layers.attention.deepseek_v4_backend import DeepseekV4AttnBackend
from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import (
    force_prefill_selection,
)
from sglang.srt.layers.attention.dsv4.v41_indexer.types import PrefillInputs
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import get_forward, override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

UNFORCED = 9


def _inputs(*, ratio=1, pages=True, req_rows=True, second=(5, 3)):
    """Two requests extend their last positions: 4 of 6 tokens, and by default 3
    of 5 tokens."""
    seq_lens, rows_per_request = [6, second[0]], [4, second[1]]
    columns = sum(n // ratio for n in seq_lens)
    positions = [
        p for n, rows in zip(seq_lens, rows_per_request) for p in range(n - rows, n)
    ]
    return PrefillInputs(
        indexer=None,
        layer_id=3,
        compress_ratio=ratio,
        freqs_cis=None,
        x=torch.zeros((len(positions), 1)),
        q_lora=None,
        positions=torch.tensor(positions),
        req_rows=(torch.tensor([0] * 4 + [1] * second[1]) if req_rows else None),
        req_pool_indices=torch.tensor([0, 1]),
        k_slots=100 + 3 * torch.arange(columns),
        index_plans={},
        kv_page_table=None,
        seq_lens_cpu=seq_lens,
        rows_per_request=rows_per_request,
        rows_per_request_device=torch.tensor(rows_per_request, dtype=torch.int32),
        out_raw_indices=torch.full((len(positions), 4), UNFORCED, dtype=torch.int32),
        out_page_indices=(
            torch.full((len(positions), 4), UNFORCED, dtype=torch.int32)
            if pages
            else None
        ),
    )


class TestForcePrefillSelection(CustomTestCase):
    def test_forced_rows_take_the_selection_and_its_pool_slots(self):
        inputs = _inputs()
        # Row 1 is request 0 at position 3; row 4 is request 1 at position 2, which
        # sees three positions: 5 is dropped.
        rows = torch.tensor([1, 4])
        selection = torch.tensor([[0, 2, 3, -1], [1, 5, -1, -1]], dtype=torch.int32)
        force_prefill_selection(inputs, rows, selection)
        raw, slots = inputs.out_raw_indices, inputs.out_page_indices
        self.assertEqual(raw[1].tolist(), [0, 2, 3, -1])
        self.assertEqual(raw[4].tolist(), [1, -1, -1, -1])
        # Request 1's columns follow request 0's six.
        self.assertEqual(slots[1].tolist(), [100, 106, 109, -1])
        self.assertEqual(slots[4].tolist(), [100 + 3 * 7, -1, -1, -1])
        unforced = [0, 2, 3, 5, 6]
        self.assertTrue((raw[unforced] == UNFORCED).all())
        self.assertTrue((slots[unforced] == UNFORCED).all())

    def test_compressed_positions_and_no_pool_slots(self):
        """At ratio 2 a row sees ``(position + 1) // 2`` positions; sparse prefill
        reads only the positions."""
        inputs = _inputs(ratio=2, pages=False)
        rows = torch.tensor([0, 3])  # positions 2 and 5 of request 0
        selection = torch.tensor([[0, 1, -1, -1], [2, 0, 1, -1]], dtype=torch.int32)
        force_prefill_selection(inputs, rows, selection)
        self.assertEqual(inputs.out_raw_indices[0].tolist(), [0, -1, -1, -1])
        self.assertEqual(inputs.out_raw_indices[3].tolist(), [2, 0, 1, -1])

    def test_padded_picks_of_a_request_without_columns_read_no_slot(self):
        """At ratio 2 a one-token request sees no position, and its columns start
        past the batch's last one."""
        inputs = _inputs(ratio=2, second=(1, 1))
        rows = torch.tensor([3, 4])  # request 0 at position 5, request 1 at position 0
        selection = torch.tensor([[2, 0, -1, -1], [-1] * 4], dtype=torch.int32)
        force_prefill_selection(inputs, rows, selection)
        self.assertEqual(inputs.out_page_indices[3].tolist(), [106, 100, -1, -1])
        self.assertEqual(inputs.out_page_indices[4].tolist(), [-1] * 4)
        self.assertEqual(inputs.out_raw_indices[4].tolist(), [-1] * 4)

    def test_backend_forces_the_layer_at_its_capture_slot(self):
        backend = object.__new__(DeepseekV4AttnBackend)
        backend._indexer_capturer_slots = {3: 1}
        backend.forward_metadata = SimpleNamespace(late_layer_tail=None)
        asked = []
        selection = torch.tensor([[1, 0, -1, -1]], dtype=torch.int32)

        def indexer_topk(slot):
            asked.append(slot)
            return torch.tensor([2]), selection

        forced = SimpleNamespace(indexer_topk=indexer_topk)
        inputs = _inputs()
        backend._force_low_ratio_prefill_topk(3, inputs)  # no forced forward
        backend._force_low_ratio_prefill_topk(7, inputs)  # not an index source
        self.assertTrue((inputs.out_raw_indices == UNFORCED).all())
        with get_forward().scoped(routed_experts_forced=forced):
            backend._force_low_ratio_prefill_topk(7, inputs)
            self.assertEqual(asked, [])
            backend._force_low_ratio_prefill_topk(3, inputs)
            self.assertEqual(asked, [1])
            self.assertEqual(inputs.out_raw_indices[2].tolist(), [1, 0, -1, -1])
            # Rows that are not the extend's, in order, cannot take forced rows.
            with self.assertRaisesRegex(RuntimeError, "every row of the extend"):
                backend._force_low_ratio_prefill_topk(3, _inputs(req_rows=False))
            backend.forward_metadata.late_layer_tail = object()
            with self.assertRaisesRegex(RuntimeError, "every row of the extend"):
                backend._force_low_ratio_prefill_topk(3, inputs)


class TestBoundedReplayGate(CustomTestCase):
    """Decoder SWA bounded replay runs the late layers over an extend's tail,
    which cannot take the forced rows of every position."""

    def _resolve(self, bounded, **fields):
        args = ServerArgs(
            model_path="local-deepseek-v41",
            attention_backend="dsv4",
            enable_decoder_swa_bounded_replay=bounded,
            cuda_graph_config=CudaGraphConfig(
                prefill=PhaseConfig(backend=Backend.BREAKABLE)
            ),
            **fields,
        )
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v41")
        )
        with patch(
            "sglang.srt.layers.attention.dsv4.unified_kv_gate.is_unified_kv_triton",
            return_value=False,
        ):
            deepseek_v4_hook.validate_deepseek_v41_features(args)
        return resolving_view(args).enable_decoder_swa_bounded_replay

    @override_platform(is_cuda=True, is_hip=False)
    def test_forced_indexer_rows_turn_bounded_replay_off(self):
        forced = dict(
            enable_routed_experts_forcing=True, enable_return_indexer_topk=True
        )
        self.assertIs(self._resolve(None, **forced), False)
        self.assertIs(self._resolve(False, **forced), False)
        with self.assertRaisesRegex(ValueError, "forcing of a captured indexer"):
            self._resolve(True, **forced)
        # Either alone forces no indexer rows.
        self.assertIs(self._resolve(None, enable_routed_experts_forcing=True), True)
        self.assertIs(self._resolve(None, enable_return_indexer_topk=True), True)

    @override_platform(is_cuda=False, is_hip=True)
    def test_other_platforms_force_no_indexer_rows(self):
        forced = dict(
            enable_routed_experts_forcing=True, enable_return_indexer_topk=True
        )
        self.assertIs(self._resolve(None, **forced), True)
        self.assertIs(self._resolve(True, **forced), True)


if __name__ == "__main__":
    unittest.main()
