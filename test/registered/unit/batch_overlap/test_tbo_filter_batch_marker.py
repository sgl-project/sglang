"""Regression: TBO filter_batch carries non-Optional ForwardBatch fields.

filter_batch's completeness guard raises for any non-None ForwardBatch field
missing from the child dict, so every field with a non-None default has to be
handled explicitly: the plan marker defaults to False and crashed TBO
cuda-graph capture until reset, and `out_cache_loc_is_physical` defaults to
False and breaks every split until carried. Carrying the PARENT's value matters
as much as carrying it at all: a child left at the default would mark an
already-translated loc unphysical, and a unified pool's write door would refuse
it. CPU-only.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.batch_overlap import two_batch_overlap
from sglang.srt.batch_overlap.two_batch_overlap import TboForwardBatchPreparer
from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import mimo_v2
from sglang.srt.models.mimo_v2 import MiMoV2Model
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _make_target_verify_batch(bs: int) -> ForwardBatch:
    return ForwardBatch(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=bs,
        input_ids=torch.zeros(bs, dtype=torch.long),
        positions=torch.zeros(bs, dtype=torch.long),
        out_cache_loc=torch.zeros(bs, dtype=torch.long),
        req_pool_indices=torch.zeros(bs, dtype=torch.long),
        seq_lens=torch.ones(bs, dtype=torch.int32),
        seq_lens_cpu=torch.ones(bs, dtype=torch.int32),
        seq_lens_sum=bs,
        spec_info=None,
    )


def _filter(batch: ForwardBatch, *, lo: int, hi: int) -> ForwardBatch:
    # filter_batch reads attention_backend (get_server_args) and
    # moe_dense_tp_size (get_parallel) from the published config.
    with (
        get_context().override_server_args(
            attention_backend="fa3", moe_dense_tp_size=None
        ),
        get_parallel().override(attn_tp_size=1),
    ):
        return TboForwardBatchPreparer.filter_batch(
            batch,
            start_token_index=lo,
            end_token_index=hi,
            start_seq_index=lo,
            end_seq_index=hi,
            out_num_token_non_padded=torch.tensor(hi - lo),
        )


class TestTboFilterBatchMarker(CustomTestCase):
    def test_filter_batch_slices_extend_completion_per_request(self):
        parent = _make_target_verify_batch(4)
        parent.forward_mode = ForwardMode.EXTEND
        parent.extend_num_tokens = 4
        parent.extend_is_final_cpu = [False, False, True, False]

        first = _filter(parent, lo=0, hi=2)
        second = _filter(parent, lo=2, hi=4)

        self.assertEqual(first.extend_is_final_cpu, [False, False])
        self.assertEqual(second.extend_is_final_cpu, [True, False])
        self.assertEqual(parent.extend_is_final_cpu, [False, False, True, False])

    def test_deferred_state_init_stays_on_parent(self):
        """Splitting before the deferred copy must leave the work on the parent."""
        parent = _make_target_verify_batch(4)
        parent.forward_mode = ForwardMode.EXTEND
        parent.extend_num_tokens = 4
        parent.mamba_cow_rows = (1,)
        parent.mamba_cow_src_indices = src = torch.tensor([5])
        parent.mamba_cow_dst_indices = dst = torch.tensor([6])
        parent.mamba_clear_indices = clear = torch.tensor([7])

        for child in (_filter(parent, lo=0, hi=2), _filter(parent, lo=2, hi=4)):
            self.assertEqual(child.mamba_cow_rows, ())
            self.assertIsNone(child.mamba_cow_src_indices)
            self.assertIsNone(child.mamba_cow_dst_indices)
            self.assertIsNone(child.mamba_clear_indices)

        self.assertEqual(parent.mamba_cow_rows, (1,))
        self.assertIs(parent.mamba_cow_src_indices, src)
        self.assertIs(parent.mamba_cow_dst_indices, dst)
        self.assertIs(parent.mamba_clear_indices, clear)

    def test_a_rebound_parent_hands_its_mark_to_the_child(self):
        parent = _make_target_verify_batch(8)
        parent.out_cache_loc_is_physical = True
        child = _filter(parent, lo=0, hi=4)
        self.assertTrue(child.out_cache_loc_is_physical)

    def test_pre_planned_parent_does_not_leak_ready_into_children(self):
        parent = _make_target_verify_batch(8)
        parent.mark_forward_metadata_ready(replan_equivalent=True)
        child = _filter(parent, lo=0, hi=4)
        self.assertFalse(child.forward_metadata_ready)
        self.assertFalse(child.forward_metadata_replan_equivalent)

    def test_filter_batch_children_inherit_deferred_logits(self):
        """A graph that defers logits to an eager tail defers them for both
        TBO halves; a child that reset the flag would run the logits processor
        inside the captured body."""
        for deferred in (False, True):
            with self.subTest(deferred=deferred):
                parent = _make_target_verify_batch(8)
                parent.defer_logits_to_eager = deferred
                child = _filter(parent, lo=0, hi=4)
                self.assertEqual(child.defer_logits_to_eager, deferred)

    def test_filter_batch_drops_attention_kv_len_lower_bound(self):
        """init_new sets the bound on every one-request batch, so a TBO split
        of one would trip the completeness guard unless children drop it."""
        parent = _make_target_verify_batch(8)
        parent.attention_kv_len_lower_bound = 7
        child = _filter(parent, lo=0, hi=4)
        self.assertIsNone(child.attention_kv_len_lower_bound)

    def test_filter_batch_drops_input_candidate_selectors(self):
        """The parent's logits processor reads the selectors, as it reads
        top_logprobs_nums; a batch with one must still split."""
        parent = _make_target_verify_batch(8)
        parent.input_candidate_selectors = [object()] + [None] * 7
        child = _filter(parent, lo=0, hi=4)
        self.assertIsNone(child.input_candidate_selectors)

    def test_split_rebases_extend_start_loc_to_child_tokens(self):
        """Each child's token buffers start at its own row 0, so its per-request
        extend offsets must too; parent-relative offsets made the second child
        read other requests' tokens or run past its buffer."""
        extend_lens = [3, 2, 4]
        parent = _make_target_verify_batch(3)
        parent.forward_mode = ForwardMode.EXTEND
        parent.input_ids = torch.arange(9)
        parent.positions = torch.arange(9)
        parent.out_cache_loc = torch.arange(9)
        parent.extend_num_tokens = 9
        parent.extend_seq_lens = torch.tensor(extend_lens, dtype=torch.int32)
        parent.extend_seq_lens_cpu = extend_lens
        parent.extend_start_loc = torch.tensor([0, 3, 5], dtype=torch.int32)
        parent.tbo_split_seq_index = 1

        with (
            get_context().override_server_args(
                attention_backend="triton", moe_dense_tp_size=None
            ),
            get_parallel().override(attn_tp_size=1),
            patch.object(
                two_batch_overlap,
                "get_attn_backend",
                return_value=TboAttnBackend.__new__(TboAttnBackend),
            ),
            # Split at a request boundary, not inside a request.
            patch.object(
                two_batch_overlap, "_is_two_chunk_split_enabled", return_value=False
            ),
        ):
            TboForwardBatchPreparer.prepare_raw(
                parent, tbo_children_num_token_non_padded=torch.tensor([3, 6])
            )
        children = parent.tbo_children

        self.assertEqual(children[0].extend_start_loc.tolist(), [0])
        self.assertEqual(children[1].extend_start_loc.tolist(), [0, 2])
        self.assertEqual(parent.extend_start_loc.tolist(), [0, 3, 5])

    def test_mimo_overlaps_layers_only_with_an_a2a_backend(self):
        """MiMo's MoE op_* stages need an a2a dispatcher. Attention DP allows TBO
        with --moe-a2a-backend none, where staged layers crashed on the missing
        ep_size; the ordinary layers must run there, with aux capture."""
        hidden = torch.ones(4, 2)
        for staged in (False, True):
            with self.subTest(staged=staged):
                layer = Mock(return_value=hidden)
                model = MiMoV2Model.__new__(MiMoV2Model)
                torch.nn.Module.__init__(model)
                model.__dict__.update(
                    pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=False),
                    config=SimpleNamespace(num_hidden_layers=3),
                    layers=[layer] * 3,
                    start_layer=0,
                    end_layer=3,
                    layers_to_capture=[1],
                    _supports_staged_moe=staged,
                )
                with (
                    patch.object(mimo_v2, "residual_batch"),
                    patch.object(
                        mimo_v2, "model_forward_stages", return_value=hidden
                    ) as stages,
                ):
                    model.forward(
                        input_ids=None,
                        positions=None,
                        forward_batch=SimpleNamespace(can_run_tbo=True),
                        input_embeds=hidden,
                    )
                self.assertEqual(stages.called, staged)
                self.assertEqual(layer.call_count, 1 if staged else 3)
                captures = [
                    call.kwargs["captured_last_layer_outputs"] is not None
                    for call in layer.call_args_list
                ]
                self.assertEqual(captures, [False] if staged else [False, True, False])

    def test_filter_batch_drops_aux_hidden_states_buffer(self):
        """Decode graph capture sets the shared aux output on the parent before
        the TBO split; children must not inherit it."""
        parent = _make_target_verify_batch(8)
        parent.aux_hidden_states_buffer = torch.empty(8, 12)
        child = _filter(parent, lo=0, hi=4)
        self.assertIsNone(child.aux_hidden_states_buffer)


def _make_valued_batch(bs: int) -> ForwardBatch:
    # Distinct per-position values so a filtered slice is unambiguous.
    return ForwardBatch(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=bs,
        input_ids=torch.arange(bs, dtype=torch.long),
        positions=torch.arange(bs, dtype=torch.long),
        out_cache_loc=torch.arange(bs, dtype=torch.long) + 100,
        req_pool_indices=torch.arange(bs, dtype=torch.long),
        seq_lens=torch.arange(1, bs + 1, dtype=torch.int32),
        seq_lens_cpu=torch.arange(1, bs + 1, dtype=torch.int32),
        seq_lens_sum=int(torch.arange(1, bs + 1).sum()),
        spec_info=None,
    )


class TestTboFilterBatchOnRegistryView(CustomTestCase):
    """TBO runs one forward on the parent and splits via filter_batch, so an
    eager registry-backed view must filter into children identically to the raw
    batch."""

    def _registry_view(self, batch: ForwardBatch) -> ForwardBatch:
        from sglang.srt.model_executor.cuda_graph_buffer_registry import (
            build_decode_registry,
        )

        bs = batch.batch_size
        reg = build_decode_registry(
            device=torch.device("cpu"),
            max_bs=bs,
            max_num_token=bs,
            seq_len_fill_value=1,
            cache_loc_dtype=torch.int64,
            register_global_num_tokens=False,  # eager decode config
            share_pool=False,
            source=None,
        )
        reg.fill_from(
            batch, raw_bs=bs, padded_bs=bs, raw_num_tokens=bs, padded_num_tokens=bs
        )
        view = reg.extract_buffer(
            padded_bs=bs, padded_num_tokens=bs, forward_batch_template=batch
        )
        # The buffered fields are registry buffers (distinct storage), same values.
        self.assertNotEqual(view.input_ids.data_ptr(), batch.input_ids.data_ptr())
        self.assertTrue(torch.equal(view.input_ids, batch.input_ids))
        return view

    def test_filter_registry_view_matches_raw_batch(self):
        raw_child = _filter(_make_valued_batch(8), lo=0, hi=4)
        view_child = _filter(self._registry_view(_make_valued_batch(8)), lo=0, hi=4)

        self.assertEqual(view_child.batch_size, raw_child.batch_size)
        for f in (
            "input_ids",
            "positions",
            "out_cache_loc",
            "seq_lens",
            "seq_lens_cpu",
            "req_pool_indices",
        ):
            self.assertTrue(
                torch.equal(getattr(view_child, f), getattr(raw_child, f)),
                f"{f} differs between raw-batch and registry-view filtering",
            )
        # filter_batch still resets the plan marker on the child.
        self.assertFalse(view_child.forward_metadata_ready)


if __name__ == "__main__":
    unittest.main()
