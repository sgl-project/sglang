"""DFLASH decoding under pipeline parallelism.

The draft lives on the last stage only, and the earlier stages need a round's
block before they run their layers over it. So the last stage drafts the next
round's block right after it accepts the current one, the output relay carries
it to every stage, and each round verifies a relayed block.
"""

import dataclasses
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.aux_hidden_states import (  # noqa: E402
    AuxHiddenStateList,
    AuxHiddenStatePacker,
    RelaysDFlashCaptures,
    adopt_pp_aux_hidden_states,
    pack_aux_hidden_states,
    relay_pp_aux_hidden_states,
    relays_dflash_captures,
)
from sglang.srt.layers.utils.common import PPMissingLayer  # noqa: E402
from sglang.srt.managers.schedule_batch import ScheduleBatch  # noqa: E402
from sglang.srt.managers.scheduler_pp_mixin import (  # noqa: E402
    SchedulerPPMixin,
    _pp_exchange_outputs_before_forward,
    _pp_snapshot_forward_batch,
)
from sglang.srt.managers.utils import GenerationBatchResult  # noqa: E402
from sglang.srt.mem_cache.kv.track_slots import (  # noqa: E402
    EMPTY_TRACKING,
    StateTrackMetadata,
)
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors  # noqa: E402
from sglang.srt.model_executor.forward_mode import (  # noqa: E402
    CaptureHiddenMode,
    ForwardMode,
)
from sglang.srt.models.llama import LlamaForCausalLM  # noqa: E402
from sglang.srt.models.qwen3 import Qwen3ForCausalLM  # noqa: E402
from sglang.srt.speculative import dflash_info_v2, dflash_worker_v2  # noqa: E402
from sglang.srt.speculative.dflash_info_v2 import (  # noqa: E402
    DFlashDraftInputV2,
    DFlashPPRelayInput,
    prepare_block_verify_forward,
)
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2  # noqa: E402
from sglang.srt.speculative.pp_spec_relay import PPSpecRelayInput  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

BLOCK = 4


def _relay(rids, first_token=10):
    tokens = torch.arange(len(rids) * BLOCK).view(len(rids), BLOCK) + first_token
    return DFlashPPRelayInput(rids=list(rids), tokens=tokens)


def _slots(req_pool_indices, req_to_token, start_offset, end_offset, **kwargs):
    """Host stand-in for the cache-loc kernel."""
    return torch.cat(
        [
            req_to_token[row, start:end]
            for row, start, end in zip(
                req_pool_indices.tolist(), start_offset.tolist(), end_offset.tolist()
            )
        ]
    )


class TestDFlashPPRelayInput(CustomTestCase):
    def test_a_request_out_of_prefill_carries_only_its_sampled_token(self):
        relay = DFlashPPRelayInput.degenerate(
            rids=["a", "b"], bonus_tokens=torch.tensor([7, 9]), num_draft_tokens=BLOCK
        )
        self.assertIsInstance(relay, DFlashPPRelayInput)
        self.assertEqual(relay.tokens.tolist(), [[7, 0, 0, 0], [9, 0, 0, 0]])

    def test_filter_keeps_rows_and_drops_the_rounds_draft_input(self):
        relay = _relay(["a", "b", "c"])
        relay.draft_input = object()
        kept = relay.tokens[[0, 2]].clone()
        relay.filter_batch(torch.tensor([0, 2]), [0, 2])
        self.assertEqual(relay.rids, ["a", "c"])
        self.assertTrue(torch.equal(relay.tokens, kept))
        self.assertIsNone(relay.draft_input)

    def test_merge_takes_in_a_batch_from_prefill(self):
        relay = _relay(["a"])
        relay.draft_input = object()
        relay.merge_batch(
            DFlashPPRelayInput.degenerate(
                rids=["b"], bonus_tokens=torch.tensor([3]), num_draft_tokens=BLOCK
            )
        )
        self.assertEqual(relay.rids, ["a", "b"])
        self.assertEqual(relay.tokens[1].tolist(), [3, 0, 0, 0])
        self.assertIsNone(relay.draft_input)

    def test_adopt_folds_relayed_rows_in_by_request(self):
        live = _relay(["a", "b", "c"])
        untouched = live.tokens[1].clone()
        relayed = _relay(["c", "a"], first_token=100)
        live.adopt(relayed)
        self.assertTrue(torch.equal(live.tokens[0], relayed.tokens[1]))
        self.assertTrue(torch.equal(live.tokens[1], untouched))
        self.assertTrue(torch.equal(live.tokens[2], relayed.tokens[0]))

    def test_reindex_keeps_the_relay_type(self):
        relay = _relay(["a", "b"])
        reordered = relay.reindex(["b", "a"])
        self.assertIsInstance(reordered, DFlashPPRelayInput)
        self.assertTrue(torch.equal(reordered.tokens, relay.tokens[[1, 0]]))
        self.assertIs(
            type(PPSpecRelayInput(["a"], relay.tokens[:1]).reindex(["a"])),
            PPSpecRelayInput,
        )

    def test_prepare_for_decode_builds_the_rounds_draft_input(self):
        relay = _relay(["a", "b"])
        batch = SimpleNamespace(seq_lens=torch.tensor([5, 30]))
        with mock.patch.object(DFlashDraftInputV2, "prepare_for_decode") as prepare:
            relay.prepare_for_decode(batch)
        prepare.assert_called_once_with(batch)
        self.assertEqual(relay.draft_input.bonus_tokens.tolist(), [10, 14])
        self.assertEqual(relay.draft_input.new_seq_lens.tolist(), [5, 30])

    def test_later_rounds_reuse_the_preparation_buffers(self):
        relay = _relay(["a", "b"])
        batch = SimpleNamespace(seq_lens=torch.tensor([5, 30]))
        # All of them: they are allocated together, on the size of one.
        names = [
            field.name
            for field in dataclasses.fields(DFlashDraftInputV2)
            if field.name.startswith("_prepare_")
        ]

        def grow(draft_input, batch):
            for name in names:
                if getattr(draft_input, name) is None:
                    setattr(draft_input, name, torch.empty(32))

        with mock.patch.object(
            DFlashDraftInputV2, "prepare_for_decode", autospec=True, side_effect=grow
        ):
            relay.prepare_for_decode(batch)
            first = relay.draft_input
            relay.filter_batch(torch.tensor([1]), [1])
            relay.prepare_for_decode(SimpleNamespace(seq_lens=torch.tensor([31])))
        self.assertIsNot(relay.draft_input, first)
        for name in names:
            with self.subTest(name):
                self.assertIs(getattr(relay.draft_input, name), getattr(first, name))

    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
    def test_preparation_buffers_on_the_current_device_are_kept(self):
        """A reused draft input names its device "cuda"; its buffers report
        the current device by index and must not be grown again."""
        draft_input = DFlashDraftInputV2.create_idle_input(torch.device("cuda"))
        draft_input._ensure_prepare_length_buffers(4, "cuda")
        first = draft_input._prepare_cur_kv_lens_gpu_buf
        draft_input._ensure_prepare_length_buffers(4, "cuda")
        self.assertIs(draft_input._prepare_cur_kv_lens_gpu_buf, first)

    def test_block_lies_past_the_committed_lengths(self):
        relay = _relay(["a", "b"])
        batch = SimpleNamespace(
            seq_lens=torch.tensor([5, 30]), req_pool_indices=torch.tensor([1, 0])
        )
        req_to_token = torch.arange(200).view(2, 100)
        with mock.patch.object(
            dflash_info_v2, "assign_extend_cache_locs_func", side_effect=_slots
        ):
            positions, cache_loc = relay.block_layout(batch, req_to_token)
        self.assertEqual(positions.tolist(), [[5, 6, 7, 8], [30, 31, 32, 33]])
        self.assertEqual(cache_loc.tolist(), [[105, 106, 107, 108], [30, 31, 32, 33]])

    def test_a_stage_without_the_draft_verifies_the_relayed_block(self):
        relay = _relay(["a", "b"])
        relay.draft_input = SimpleNamespace(nxt_kv_lens_cpu=None)
        committed = torch.tensor([5, 30])
        batch = SimpleNamespace(
            seq_lens=committed,
            req_pool_indices=torch.tensor([0, 1]),
            seq_lens_cpu=committed.clone(),
            seq_lens_sum=35,
        )
        target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                req_to_token_pool=SimpleNamespace(
                    req_to_token=torch.arange(200).view(2, 100)
                )
            )
        )
        seen = {}

        def prepare(verify_input, batch, worker, *, defer_metadata_init):
            seen.update(
                tokens=verify_input.draft_token.tolist(),
                positions=verify_input.positions.tolist(),
                out_cache_loc=batch.out_cache_loc.tolist(),
                host_bound=batch.seq_lens_cpu.tolist(),
                capture=verify_input.capture_hidden_mode,
            )
            return forward_batch, True

        forward_batch = mock.Mock()
        with (
            mock.patch.object(
                dflash_info_v2, "assign_extend_cache_locs_func", side_effect=_slots
            ),
            mock.patch.object(
                dflash_info_v2.DFlashVerifyInput,
                "prepare_for_verify",
                autospec=True,
                side_effect=prepare,
            ),
        ):
            result = relay.prepare_for_verify(batch, target_worker)

        self.assertEqual(result, (forward_batch, True))
        self.assertEqual(seen["tokens"], relay.tokens.reshape(-1).tolist())
        self.assertEqual(seen["positions"], [5, 6, 7, 8, 30, 31, 32, 33])
        self.assertEqual(seen["out_cache_loc"], [5, 6, 7, 8, 130, 131, 132, 133])
        # The draft conditions on every position of the block.
        self.assertEqual(seen["capture"], CaptureHiddenMode.FULL)
        # The verify plans over the block; the batch keeps its committed lengths.
        self.assertEqual(seen["host_bound"], [5 + BLOCK, 30 + BLOCK])
        self.assertEqual(batch.seq_lens_cpu.tolist(), [5, 30])
        self.assertEqual(batch.seq_lens_sum, 35)
        forward_batch.mark_forward_metadata_ready.assert_called_once_with()

    def test_verify_plans_from_the_reservation_without_host_lengths(self):
        reserved = torch.tensor([13, 38])
        batch = SimpleNamespace(seq_lens_cpu=None, seq_lens_sum=0)
        verify_input = mock.Mock(draft_token_num=BLOCK)
        verify_input.prepare_for_verify.side_effect = lambda *args, **kwargs: (
            batch.seq_lens_cpu,
            batch.seq_lens_sum,
        )
        planned = prepare_block_verify_forward(
            batch,
            object(),
            verify_input,
            SimpleNamespace(nxt_kv_lens_cpu=reserved, nxt_kv_lens_sum=51),
            defer_metadata_init=True,
        )
        self.assertIs(planned[0], reserved)
        self.assertEqual(planned[1], 51)
        self.assertIsNone(batch.seq_lens_cpu)
        self.assertTrue(
            verify_input.prepare_for_verify.call_args.kwargs["defer_metadata_init"]
        )


def _scheduler():
    scheduler = SchedulerPPMixin()
    scheduler._pp_spec_relay = True
    scheduler.device = "cpu"
    return scheduler


def _batch(rids, spec_info=None, forward_mode=ForwardMode.DECODE):
    return SimpleNamespace(
        reqs=[SimpleNamespace(rid=rid) for rid in rids],
        spec_info=spec_info,
        forward_mode=forward_mode,
        batch_size=lambda: len(rids),
        spec_algorithm=SpeculativeAlgorithm.DFLASH,
        return_logprob=False,
    )


class TestSchedulerBlockRelay(CustomTestCase):
    def test_relay_rows_take_the_algorithms_form(self):
        scheduler = _scheduler()
        self.assertIs(scheduler._pp_spec_relay_type(_batch(["a"])), DFlashPPRelayInput)
        eagle = _batch(["a"])
        eagle.spec_algorithm = SpeculativeAlgorithm.EAGLE
        self.assertIs(scheduler._pp_spec_relay_type(eagle), PPSpecRelayInput)

    def test_a_block_round_launches_before_the_output_exchange(self):
        def exchanges_first(batch, **overrides):
            kwargs = dict(spec_relay=True, is_last_rank=False, async_batch_depth=0)
            return _pp_exchange_outputs_before_forward(batch, **{**kwargs, **overrides})

        block_round = _batch(["a"])
        block_round.is_extend_in_batch = False
        self.assertFalse(exchanges_first(block_round))
        self.assertTrue(exchanges_first(block_round, async_batch_depth=1))
        # A tree round rebuilds its tree against the exchanged outputs.
        tree_round = _batch(["a"])
        tree_round.is_extend_in_batch = False
        tree_round.spec_algorithm = SpeculativeAlgorithm.EAGLE
        self.assertTrue(exchanges_first(tree_round))
        self.assertFalse(exchanges_first(tree_round, is_last_rank=True))
        # A prefill has no tree to rebuild.
        tree_round.forward_mode = ForwardMode.EXTEND
        self.assertFalse(exchanges_first(tree_round))

    def test_the_relayed_commit_tracks_into_the_verify_time_slots(self):
        """Forward isolation puts back the track slots the batch had before the
        verify, which a filter may have cleared. The snapshot the relayed commit
        runs against keeps the ones the verify ran with, unless no row can cross
        a tracking boundary (every 128 tokens here, over blocks of 16)."""
        verify_slots = torch.tensor([7, 9])
        batch_slots = torch.tensor([1, 2])

        def tracked_slots(result, committed_lens):
            # A real batch: the snapshot depends on which fields copy() keeps
            # and which of them can be set.
            batch = ScheduleBatch(
                reqs=[
                    SimpleNamespace(kv=SimpleNamespace(kv_committed_len=committed_len))
                    for committed_len in committed_lens
                ],
                req_pool_indices=torch.tensor([3, 5]),
                tree_cache=SimpleNamespace(page_size=1),
                spec_algorithm=SpeculativeAlgorithm.DFLASH,
                state_track_metadata=StateTrackMetadata(indices=batch_slots),
            )
            with (
                mock.patch(
                    "sglang.srt.managers.scheduler_pp_mixin.mamba_track_grid",
                    return_value=128,
                ),
                mock.patch(
                    "sglang.srt.managers.scheduler_pp_mixin.get_spec",
                    return_value=SimpleNamespace(speculative_num_draft_tokens=16),
                ),
            ):
                return _pp_snapshot_forward_batch(batch, result).mamba_track_indices

        verified = GenerationBatchResult(
            spec_verify_out_cache_loc=torch.arange(8),
            spec_verify_track_metadata=StateTrackMetadata(indices=verify_slots),
        )
        for committed_lens in ([64, 112], [255, 64]):
            self.assertIs(tracked_slots(verified, committed_lens), verify_slots)
        for committed_lens in ([64, 111], [100, 128]):
            self.assertIsNone(tracked_slots(verified, committed_lens))
        # A model with nothing to track keeps the shared empty metadata.
        untracked = GenerationBatchResult(spec_verify_out_cache_loc=torch.arange(8))
        snapshot = _pp_snapshot_forward_batch(
            ScheduleBatch(
                reqs=[],
                req_pool_indices=torch.tensor([3]),
                spec_algorithm=SpeculativeAlgorithm.DFLASH,
                state_track_metadata=StateTrackMetadata(indices=batch_slots),
            ),
            untracked,
        )
        self.assertIs(snapshot.state_track_metadata, EMPTY_TRACKING)
        # A prefill round leaves the batch's own slots alone.
        self.assertIs(tracked_slots(GenerationBatchResult(), [64, 111]), batch_slots)

    def test_a_relayed_block_becomes_the_requests_rows(self):
        scheduler = _scheduler()
        batch = _batch(["b", "a"])
        chain = torch.arange(2 * BLOCK)
        outputs = PPProxyTensors({"spec_next_chain": chain})
        with mock.patch(
            "sglang.srt.managers.scheduler_pp_mixin.get_spec",
            return_value=SimpleNamespace(speculative_num_draft_tokens=BLOCK),
        ):
            scheduler._pp_spec_adopt_relayed_tree(batch, ["a", "b"], outputs)
        self.assertIsInstance(batch.spec_info, DFlashPPRelayInput)
        self.assertEqual(batch.spec_info.rids, ["b", "a"])
        self.assertEqual(batch.spec_info.tokens.tolist(), [[4, 5, 6, 7], [0, 1, 2, 3]])

    def test_a_round_without_a_draft_relays_only_the_bonus_token(self):
        scheduler = _scheduler()
        batch = _batch(["a"])
        outputs = PPProxyTensors({"spec_bonus_tokens": torch.tensor([42])})
        with mock.patch(
            "sglang.srt.managers.scheduler_pp_mixin.get_spec",
            return_value=SimpleNamespace(speculative_num_draft_tokens=BLOCK),
        ):
            scheduler._pp_spec_adopt_relayed_tree(batch, ["a"], outputs)
        self.assertIsInstance(batch.spec_info, DFlashPPRelayInput)
        self.assertEqual(batch.spec_info.tokens.tolist(), [[42, 0, 0, 0]])

    def test_a_block_relays_no_tree_topology(self):
        scheduler = _scheduler()
        result = GenerationBatchResult(
            next_token_ids=torch.zeros(BLOCK, dtype=torch.int64),
            accept_lens=torch.tensor([2]),
            new_seq_lens=torch.tensor([7]),
            next_draft_input=SimpleNamespace(
                bonus_tokens=torch.tensor([5]), topk_p=torch.empty((1, 0))
            ),
            next_verify_chain=torch.arange(BLOCK),
        )
        tensors = scheduler._pp_prepare_tensor_dict(result, _batch(["a"]))
        self.assertTrue(torch.equal(tensors["spec_next_chain"], torch.arange(BLOCK)))
        # The chain carries the bonus in column 0.
        self.assertNotIn("spec_bonus_tokens", tensors)
        self.assertNotIn("spec_next_parents", tensors)
        self.assertNotIn("spec_next_top_scores", tensors)
        # The block's draft input has no EAGLE-shaped fields to relay.
        self.assertNotIn("draft_topk_p", tensors)

    def test_the_relayed_block_is_the_verify_input(self):
        scheduler = _scheduler()
        relay = _relay(["a", "b"])
        batch = _batch(["a", "b"], spec_info=relay)
        scheduler._pp_spec_rebuild_verify_input(batch)
        self.assertIs(batch.spec_info, relay)

    def test_rows_of_another_composition_are_refused(self):
        scheduler = _scheduler()
        batch = _batch(["b", "a"], spec_info=_relay(["a", "b"]))
        with self.assertRaisesRegex(RuntimeError, "do not match the batch"):
            scheduler._pp_spec_rebuild_verify_input(batch)

    def test_a_stage_without_the_draft_verifies_the_relayed_block(self):
        scheduler = _scheduler()
        scheduler.tp_worker = object()
        relay = _relay(["a"])
        batch = _batch(["a"], spec_info=relay)
        with mock.patch.object(
            DFlashPPRelayInput, "prepare_for_verify", return_value=("fb", True)
        ) as prepare:
            self.assertEqual(
                scheduler._pp_spec_prepare_verify_forward(batch), ("fb", True)
            )
        prepare.assert_called_once_with(batch, scheduler.tp_worker)

    def test_a_stage_without_the_draft_verifies_the_rebuilt_tree(self):
        scheduler = _scheduler()
        scheduler.tp_worker = object()
        scheduler.req_to_token_pool = object()
        batch = _batch(["a"], spec_info=object())
        batch.spec_algorithm = SpeculativeAlgorithm.EAGLE
        with mock.patch(
            "sglang.srt.speculative.eagle_utils.eagle_prepare_for_verify",
            autospec=True,
            return_value=("fb", True),
        ) as prepare:
            self.assertEqual(
                scheduler._pp_spec_prepare_verify_forward(batch), ("fb", True)
            )
        prepare.assert_called_once_with(
            batch.spec_info, scheduler.req_to_token_pool, batch, scheduler.tp_worker
        )


class TestTargetRelaysAuxHiddenStates(CustomTestCase):
    def test_each_stage_counts_the_captures_relayed_to_it(self):
        for model_cls in (LlamaForCausalLM, Qwen3ForCausalLM):
            for start_layer, last, relayed in (
                (0, False, 0),
                (16, False, 2),
                (17, True, 3),
            ):
                with self.subTest(model=model_cls.__name__, start_layer=start_layer):
                    model = SimpleNamespace(
                        pp_group=SimpleNamespace(is_last_rank=last),
                        model=SimpleNamespace(start_layer=start_layer),
                        config=SimpleNamespace(hidden_size=8),
                    )
                    model_cls.set_dflash_layers_to_capture(model, [1, 8, 15, 22, 29])
                    # A layer's output is captured as the next layer's input.
                    self.assertEqual(model.model.layers_to_capture, [2, 9, 16, 23, 30])
                    self.assertEqual(
                        model_cls.get_pp_proxy_dspark_hidden_size(model), 8 * relayed
                    )
                    # Only the last stage returns the captures with its output.
                    self.assertEqual(model.capture_aux_hidden_states, last)

    def test_a_decoder_without_pipeline_stages_relays_nothing(self):
        # Llama 4's decoder holds every layer and has no start_layer.
        model = SimpleNamespace(
            pp_group=SimpleNamespace(is_last_rank=True),
            model=SimpleNamespace(),
            config=SimpleNamespace(hidden_size=8),
        )
        LlamaForCausalLM.set_dflash_layers_to_capture(model, [1, 8])
        self.assertEqual(model.model.layers_to_capture, [2, 9])
        self.assertEqual(LlamaForCausalLM.get_pp_proxy_dspark_hidden_size(model), 0)
        self.assertTrue(model.capture_aux_hidden_states)

    def test_captures_ride_the_proxy_from_stage_to_stage(self):
        captures = [torch.full((3, 2), float(layer)) for layer in range(3)]
        for collector in (AuxHiddenStateList, lambda: AuxHiddenStatePacker(3)):
            first = collector()
            first.append(captures[0])
            proxy = relay_pp_aux_hidden_states(
                PPProxyTensors({"hidden_states": torch.zeros(3, 2)}), first
            )
            middle = collector()
            adopt_pp_aux_hidden_states(middle, proxy)
            middle.append(captures[1])
            proxy = relay_pp_aux_hidden_states(
                PPProxyTensors({"hidden_states": torch.zeros(3, 2)}), middle
            )
            last = collector()
            adopt_pp_aux_hidden_states(last, proxy)
            last.append(captures[2])
            packed = (
                last.finalize()
                if isinstance(last, AuxHiddenStatePacker)
                else pack_aux_hidden_states(last)
            )
            self.assertTrue(torch.equal(packed, torch.cat(captures, dim=-1)))

    def test_captures_keep_their_width_beside_a_wider_stream(self):
        captures = [torch.full((3, 2), float(layer)) for layer in range(2)]
        proxy = relay_pp_aux_hidden_states(
            PPProxyTensors({"hidden_states": torch.zeros(3, 8)}),
            AuxHiddenStateList(captures),
        )
        collected = AuxHiddenStateList()
        adopt_pp_aux_hidden_states(collected, proxy, hidden_size=2)
        self.assertEqual(len(collected), 2)
        self.assertTrue(torch.equal(collected[1], captures[1]))

    def test_a_stage_without_captures_relays_none(self):
        proxy = relay_pp_aux_hidden_states(
            PPProxyTensors({"hidden_states": torch.zeros(3, 2)}), AuxHiddenStateList()
        )
        self.assertEqual(list(proxy.tensors), ["hidden_states"])
        collected = AuxHiddenStateList()
        adopt_pp_aux_hidden_states(collected, proxy)
        adopt_pp_aux_hidden_states(collected, None)
        self.assertEqual(len(collected), 0)


def _worker(**attrs):
    """The worker state the methods under test read."""
    worker = SimpleNamespace(**attrs)
    worker._detach_from_accept_buffers = lambda result: (
        DFlashWorkerV2._detach_from_accept_buffers(worker, result)
    )
    return worker


class TestLastStageRound(CustomTestCase):
    def test_a_recurrent_target_relays_the_accept_chain(self):
        result = GenerationBatchResult(
            next_token_ids=torch.zeros(2 * BLOCK, dtype=torch.long),
            accept_lens=torch.tensor([1, BLOCK]),
            new_seq_lens=torch.tensor([10, 12]),
            next_draft_input=SimpleNamespace(bonus_tokens=torch.tensor([5, 6])),
        )
        worker = _worker(
            _need_mamba_verify_commit=True,
            block_size=BLOCK,
            device="cpu",
            _relayed_block=lambda batch, relay: None,
            _verify_block=lambda *args, **kwargs: result,
            _draft_block=lambda *args, **kwargs: SimpleNamespace(
                tokens=torch.zeros(2, BLOCK, dtype=torch.long)
            ),
        )
        out = DFlashWorkerV2._forward_relayed_block(
            worker, object(), SimpleNamespace(draft_input=None), None, None
        )
        # Row i's verify steps start at i * BLOCK; -1 past the accepted ones.
        self.assertEqual(out.accept_index.tolist(), [[0, -1, -1, -1], [4, 5, 6, 7]])

    def test_verifies_the_relayed_block_then_drafts_the_next(self):
        calls = []
        relay = _relay(["a"])
        relay.draft_input = "this round's draft input"
        accept_buffers = dict(
            next_token_ids=torch.tensor([10, 11, 5, 0]),
            accept_lens=torch.tensor([3]),
            new_seq_lens=torch.tensor([9]),
            bonus_tokens=torch.tensor([5]),
        )
        result = GenerationBatchResult(
            next_token_ids=accept_buffers["next_token_ids"],
            accept_lens=accept_buffers["accept_lens"],
            new_seq_lens=accept_buffers["new_seq_lens"],
            next_draft_input=SimpleNamespace(
                bonus_tokens=accept_buffers["bonus_tokens"]
            ),
        )
        ahead = SimpleNamespace(tokens=torch.arange(BLOCK).view(1, BLOCK))

        def verify(batch, draft_input, block, *, on_publish, pp_proxy_tensors):
            calls.append(("verify", draft_input, block, pp_proxy_tensors))
            return result

        def draft(batch, draft_input, *, bonus_tokens, prefix_lens, prefix_lens_cpu):
            calls.append(
                ("draft", draft_input, bonus_tokens.tolist(), prefix_lens.tolist())
            )
            # Committed lengths are not read back to the host for the draft.
            self.assertIsNone(prefix_lens_cpu)
            return ahead

        worker = _worker(
            _need_mamba_verify_commit=False,
            _relayed_block=lambda batch, relay: "relayed block",
            _verify_block=verify,
            _draft_block=draft,
        )
        out = DFlashWorkerV2._forward_relayed_block(
            worker, object(), relay, None, "proxy"
        )

        self.assertEqual(
            calls,
            [
                ("verify", "this round's draft input", "relayed block", "proxy"),
                ("draft", "this round's draft input", [5], [9]),
            ],
        )
        self.assertEqual(out.next_verify_chain.tolist(), [0, 1, 2, 3])
        # The pipeline sends a round's result after later rounds have reused
        # the worker's block and accept buffers.
        ahead.tokens.zero_()
        for buffer in accept_buffers.values():
            buffer.fill_(-1)
        self.assertEqual(out.next_verify_chain.tolist(), [0, 1, 2, 3])
        self.assertEqual(out.next_token_ids.tolist(), [10, 11, 5, 0])
        self.assertEqual(out.accept_lens.tolist(), [3])
        self.assertEqual(out.new_seq_lens.tolist(), [9])
        # The chain roots the next round; no separate draft input is kept.
        self.assertIsNone(out.next_draft_input)

    def test_only_an_embedding_on_another_stage_is_copied(self):
        copied = torch.nn.Embedding(2, 2)
        for embedding, expected in (
            (PPMissingLayer(), copied),
            (torch.nn.Embedding(2, 2), None),
        ):
            with self.subTest(type(embedding).__name__):
                worker = _worker(
                    _pp_input_embedding=None,
                    device="cpu",
                    draft_model=SimpleNamespace(),
                    _target_worker=SimpleNamespace(
                        model_runner=SimpleNamespace(
                            model=SimpleNamespace(
                                get_input_embeddings=lambda: embedding
                            ),
                            model_config=None,
                            load_config=None,
                            dtype=torch.float32,
                        )
                    ),
                )
                with mock.patch.object(
                    dflash_worker_v2, "load_target_input_embedding", return_value=copied
                ):
                    DFlashWorkerV2._load_pp_input_embedding(worker)
                self.assertIs(worker._pp_input_embedding, expected)

    def test_a_copied_embedding_table_needs_no_noise_scale(self):
        # A target whose embedding module scales its rows says how to get the
        # raw ones back; this worker's own copy of the table is already raw.
        target = SimpleNamespace(get_dflash_noise_embedding_scale=lambda: 0.25)

        def scale(pp_input_embedding, model=target):
            return DFlashWorkerV2._resolve_noise_embed_scale(
                _worker(
                    _pp_input_embedding=pp_input_embedding,
                    _target_worker=SimpleNamespace(
                        model_runner=SimpleNamespace(model=model)
                    ),
                )
            )

        self.assertEqual(scale(None), 0.25)
        self.assertEqual(scale(object()), 1.0)
        self.assertEqual(scale(None, model=SimpleNamespace()), 1.0)

    def test_a_target_that_relays_too_few_captures_is_refused(self):
        class Target(RelaysDFlashCaptures):
            pp_proxy_dspark_hidden_size = 8

        worker = _worker(
            _target_worker=SimpleNamespace(model_runner=SimpleNamespace(model=Target()))
        )
        hidden = torch.zeros(3, 4)
        DFlashWorkerV2._check_relayed_captures(
            worker,
            PPProxyTensors(
                {"hidden_states": hidden, "dspark_hidden_states": torch.zeros(3, 8)}
            ),
        )
        with self.assertRaisesRegex(RuntimeError, "0 wide.*needs 8"):
            DFlashWorkerV2._check_relayed_captures(
                worker, PPProxyTensors({"hidden_states": hidden})
            )
        # One of its two target layers.
        with self.assertRaisesRegex(RuntimeError, "4 wide.*needs 8"):
            DFlashWorkerV2._check_relayed_captures(
                worker,
                PPProxyTensors(
                    {"hidden_states": hidden, "dspark_hidden_states": hidden}
                ),
            )

    def test_unsupported_drafts_and_targets_are_refused(self):
        class Decoder:
            @relays_dflash_captures
            def forward(self):
                pass

        class OwnForward(Decoder):
            def forward(self):
                pass

        class Target(RelaysDFlashCaptures):
            def __init__(self, decoder):
                self.model = decoder

        def target(model=None):
            model = Target(Decoder()) if model is None else model
            return SimpleNamespace(model=model, model_config=None)

        def worker(target_runner=None, **overrides):
            target_runner = target_runner or target()
            state = dict(
                selector=None,
                _is_domino=False,
                corrector=None,
                lilicorr=None,
                xpress=None,
                draft_model=SimpleNamespace(),
                _verify_planner=None,
                _megakernel_dflash_runtime=None,
                model_runner=target_runner,
                _target_worker=SimpleNamespace(model_runner=target_runner),
            )
            return _worker(**{**state, **overrides})

        check = DFlashWorkerV2._check_drafts_ahead_support
        cases = (
            ({"selector": object()}, "a candidate selector"),
            ({"_is_domino": True}, "Domino"),
            ({"corrector": object()}, "Domino"),
            ({"lilicorr": object()}, "LiLiCorr"),
            ({"xpress": object()}, "XPress"),
            ({"draft_model": SimpleNamespace(prepare_refinement=None)}, "DSpine"),
            ({"_verify_planner": object()}, "confidence-scheduled verify"),
            ({"_megakernel_dflash_runtime": object()}, "megakernel"),
        )
        check(worker())
        for overrides, message in cases:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, message):
                    check(worker(**overrides))
        # A target class can inherit the relay beside a decoder that runs
        # its own forward, as the vision-language and Llama 4 models do.
        for model in (SimpleNamespace(), Target(OwnForward()), Target(None)):
            with self.subTest(model=type(model).__name__):
                with self.assertRaisesRegex(ValueError, "does not relay the DFLASH"):
                    check(worker(target(model)))

    def test_only_the_decoders_that_relay_are_marked(self):
        from sglang.srt.layers.aux_hidden_states import target_relays_dflash_captures
        from sglang.srt.models.gpt_oss import GptOssModel
        from sglang.srt.models.llama import LlamaModel
        from sglang.srt.models.llama4 import Llama4Model
        from sglang.srt.models.qwen2_moe import Qwen2MoeModel
        from sglang.srt.models.qwen3 import Qwen3Model
        from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM
        from sglang.srt.models.qwen3_moe import Qwen3MoeModel
        from sglang.srt.models.qwen3_vl import Qwen3LLMModel

        def relays(decoder_cls):
            return getattr(decoder_cls.forward, "relays_dflash_captures", False)

        for decoder_cls in (
            LlamaModel,
            Qwen3Model,
            Qwen2MoeModel,
            Qwen3MoeModel,
            Qwen3_5ForCausalLM,
            GptOssModel,
        ):
            with self.subTest(decoder_cls.__name__):
                self.assertTrue(relays(decoder_cls))
        # Decoders behind a marked target class that run their own layer loop.
        self.assertFalse(relays(Qwen3LLMModel))
        self.assertFalse(relays(Llama4Model))
        self.assertFalse(target_relays_dflash_captures(SimpleNamespace()))


if __name__ == "__main__":
    unittest.main()
