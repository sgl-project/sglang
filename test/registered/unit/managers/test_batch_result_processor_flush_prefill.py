"""SchedulerBatchResultProcessor._flush_prefill: a generation prefill's per-request
KV calls are queued and run in order after the send, inside one free group. A PD
decode admission sends the first token per --disaggregation-decode-first-token-stream."""

import time
import unittest
from array import array
from contextlib import ExitStack, nullcontext
from dataclasses import MISSING, fields
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.logits_processor import (
    LogitsProcessorOutput,
    SamplingMaskStatus,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    PrefillStats,
    SchedulerMetricsReporter,
)
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import EmbeddingBatchResult, GenerationBatchResult
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.kv.alloc.band import Band
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.streaming_session import SessionSlot
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import release_only_retirer
from sglang.test.test_utils import CustomTestCase, published_topology
from sglang.test.unified_allocator_fixtures import (
    build_mamba_cache,
    setup_allocator_context,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

BRP = "sglang.srt.managers.scheduler_components.batch_result_processor"
RETIRER = "sglang.srt.managers.scheduler_components.request_retirer"
PROMPT = 12


def _req(rid, max_new_tokens=8, *, mask=False):
    params = SamplingParams(max_new_tokens=max_new_tokens)
    params.normalize(None)
    req = Req(
        rid,
        "",
        array("q", range(100, 100 + PROMPT)),
        params,
        return_sampling_mask=mask,
    )
    req.kv.req_pool_idx = 0
    req.kv.kv_committed_len = req.kv.kv_allocated_len = PROMPT
    return req


def _batch():
    """Finished (released), running (checkpointed), middle chunk (neither), and a
    sampling-mask abort (released without the checkpoint)."""
    reqs = [
        _req("r0", 1),
        _req("r1"),
        _req("r2"),
        _req("r3", mask=True),
    ]
    return ScheduleBatch(
        reqs=reqs, spec_algorithm=SpeculativeAlgorithm.NONE, chunked_req=reqs[2]
    )


def _decode_req(rid, max_new_tokens, to_finish=None):
    req = _req(rid, max_new_tokens)
    req.output_ids = [7]
    req.to_finish = to_finish
    return req


def _processor_kwargs(**kwargs):
    """The processor's required fields, None but for ``kwargs``."""
    fixed = dict.fromkeys(
        f.name for f in fields(SchedulerBatchResultProcessor) if f.default is MISSING
    )
    fixed.update(
        is_generation=True,
        model_config=SimpleNamespace(
            self_opened_think_start_ids=None,
            think_end_ids=None,
            think_end_lookahead_id=None,
            think_start_ids=None,
            think_implicit_end_ids=None,
            request_selectable_think_end_id_sequences=None,
        ),
        still_in_batch=lambda req: True,
    )
    fixed.update(kwargs)
    return fixed


def _result(batch):
    return GenerationBatchResult(
        logits_output=LogitsProcessorOutput(
            next_token_logits=None,
            next_token_sampling_mask_status=[SamplingMaskStatus.OVERFLOW]
            * len(batch.reqs),
        ),
        next_token_ids=torch.tensor([7 + i for i in range(len(batch.reqs))]),
    )


def _run(
    cls,
    *,
    hisparse=False,
    decode_reqs=None,
    auxiliary=False,
    reporter=None,
    tail_graph=None,
    embedding=False,
):
    """Return KV and output events from a generation, embedding, or decode step."""
    log = []
    allocator = Mock()
    allocator.free_group_begin.side_effect = lambda: log.append("free_group_begin")
    allocator.free_group_end.side_effect = lambda: log.append("free_group_end")
    streamer = Mock()
    streamer.stream_output.side_effect = lambda *args: log.append("send")
    hisparse_coordinator = (
        SimpleNamespace(
            release_request=lambda req: log.append(("hisparse_finished", req.rid)),
            admit_request_into_staging=lambda req: log.append(("admit", req.rid)),
        )
        if hisparse
        else None
    )
    kwargs = _processor_kwargs(
        is_generation=not embedding,
        token_to_kv_pool_allocator=allocator,
        tree_cache=SimpleNamespace(
            lease_checkpoint_state_slots=lambda reqs: nullcontext(),
            supports_swa=lambda: False,
            supports_prefix_sharing=lambda: False,
        ),
        hisparse_coordinator=hisparse_coordinator,
        request_retirer=release_only_retirer(
            tree_cache=Mock(), hisparse_coordinator=hisparse_coordinator
        ),
        output_streamer=streamer,
        beam_coordinator=Mock(),
        metrics_reporter=Mock(num_generated_tokens=0, forward_ct_decode=0),
    )
    if embedding:
        batch = ScheduleBatch(
            reqs=[_req("embedding", 1)], spec_algorithm=SpeculativeAlgorithm.NONE
        )
        result = EmbeddingBatchResult(embeddings=torch.tensor([[0.5]]))
    else:
        if decode_reqs is None:
            batch = _batch()
        else:
            batch = ScheduleBatch(
                reqs=decode_reqs,
                forward_mode=ForwardMode.DECODE,
                spec_algorithm=SpeculativeAlgorithm.NONE,
            )
        result = _result(batch)
    if auxiliary:
        result.auxiliary_host_output = Mock()
        result.auxiliary_host_output.consume.side_effect = lambda *_: log.append(
            "consume"
        )
    if reporter is not None:
        kwargs["metrics_reporter"] = reporter
        batch.prefill_stats = PrefillStats(
            log_input_tokens=12,
            log_hit_tokens=0,
            new_token_ratio=1.0,
            num_running_reqs=SimpleNamespace(total=0),
            num_new_seqs=len(batch.reqs),
        )
        result.can_run_cuda_graph = True
        if not embedding:
            result.tail_cuda_graph_replayed = tail_graph
    memory = SimpleNamespace(enable_hisparse=hisparse)
    with (
        published_topology(),
        patch(
            f"{RETIRER}.release_kv_cache",
            lambda req, tree, *, checkpoint: log.append(
                ("release", req.rid, checkpoint)
            ),
        ),
        patch(
            f"{BRP}.checkpoint_kv_cache",
            lambda req, tree: log.append(("checkpoint", req.rid)),
        ),
        patch(f"{BRP}.get_memory", lambda: memory),
    ):
        if decode_reqs is None:
            cls(**kwargs).process_batch_result_prefill(batch, result)
        else:
            cls(**kwargs).process_batch_result_decode(batch, result)
    return log


SEND = "send"
KV_CALLS = [("release", "r0", True), ("checkpoint", "r1"), ("release", "r3", False)]


class TestTailGraphBatchStats(CustomTestCase):
    def test_batch_result_keeps_tail_status_after_later_forwards(self):
        """Overlap/draft work must not replace the earlier target batch's verdict."""
        calls = []

        def forward(batch, **kwargs):
            if not calls:
                batch.tail_cuda_graph_replayed = True
            calls.append(True)
            return SimpleNamespace(
                logits_output=SimpleNamespace(next_token_logits=None),
                can_run_graph=True,
                expert_distribution_metrics=None,
                routed_experts_output=None,
                indexer_topk_output=None,
                kv_weight_version_record=None,
            )

        worker = SimpleNamespace(
            model_runner=SimpleNamespace(forward=forward),
            pp_group=SimpleNamespace(is_last_rank=True),
            is_dllm=lambda: False,
            enable_overlap=False,
            enable_spec=False,
            _maybe_finalize_elastic_cuda_graph_scale=Mock(),
        )
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            input_ids=torch.arange(4),
            seq_lens=torch.tensor([4]),
            is_prefill_only=True,
            batch_size=1,
            req_pool_indices=torch.tensor([0]),
            out_cache_loc=torch.arange(4),
            seq_lens_sum=4,
        )
        with get_context().override_server_args(enable_decoder_swa_bounded_replay=True):
            first = TpModelWorker.forward_batch_generation(
                worker, None, forward_batch=batch
            )
            second = TpModelWorker.forward_batch_generation(
                worker, None, forward_batch=batch
            )
        self.assertIs(first.tail_cuda_graph_replayed, True)
        self.assertIs(second.tail_cuda_graph_replayed, False)
        self.assertIs(first.tail_cuda_graph_replayed, True)
        with get_context().override_server_args(
            enable_decoder_swa_bounded_replay=False
        ):
            third = TpModelWorker.forward_batch_generation(
                worker, None, forward_batch=batch
            )
        self.assertIsNone(third.tail_cuda_graph_replayed)

    def test_prefill_line_uses_the_processed_batch_result(self):
        """Keep per-batch graph verdicts when logging generation and embeddings."""
        scheduler = SimpleNamespace(
            pool_stats_observer=SimpleNamespace(
                get_pool_stats=lambda: SimpleNamespace(
                    get_prefill_usage_msg_parts=lambda: []
                )
            ),
            forward_ct=0,
            waiting_queue=[],
            disaggregation_mode=None,
            kv_events_publisher=Mock(),
        )
        with (
            get_context().override_server_args(enable_decoder_swa_bounded_replay=True),
            get_parallel().override(attn_dp_rank=0, attn_tp_rank=0, attn_cp_rank=0),
        ):
            reporter = SchedulerMetricsReporter(
                scheduler=scheduler,
                metrics_collector_context=SimpleNamespace(
                    enable_metrics=False,
                    is_stats_logging_rank=True,
                    current_scheduler_metrics_enabled=False,
                ),
                metrics_collector=None,
            )
        reporter.last_prefill_stats_tic = time.perf_counter() - 1
        with self.assertLogs(
            "sglang.srt.managers.scheduler_components.metrics_reporter", level="INFO"
        ) as captured:
            for replayed in (True, False, True, None):
                _run(
                    SchedulerBatchResultProcessor,
                    reporter=reporter,
                    tail_graph=replayed,
                )
            _run(SchedulerBatchResultProcessor, reporter=reporter, embedding=True)
        self.assertEqual(len(captured.output), 5)
        for line, replayed in zip(captured.output, (True, False, True)):
            self.assertIn(f"cuda graph: True, tail cuda graph: {replayed},", line)
        for line in captured.output[3:]:
            self.assertIn("cuda graph: True,", line)
            self.assertNotIn("tail cuda graph:", line)


class TestFlushPrefill(CustomTestCase):
    def test_kv_calls_run_after_the_send(self):
        log = _run(SchedulerBatchResultProcessor)
        self.assertEqual(log, ["free_group_begin", SEND, *KV_CALLS, "free_group_end"])

    def test_auxiliary_output_can_defer_released_requests_before_send(self):
        log = _run(SchedulerBatchResultProcessor, auxiliary=True)
        self.assertLess(log.index(("release", "r0", True)), log.index("consume"))
        self.assertLess(log.index("consume"), log.index(SEND))

    def test_decode_sends_before_the_finished_release(self):
        for to_finish in (None, FINISH_ABORT()):
            with self.subTest(to_finish=to_finish):
                reqs = [_decode_req("r0", 2, to_finish), _decode_req("r1", 8)]
                self.assertEqual(
                    _run(SchedulerBatchResultProcessor, decode_reqs=reqs),
                    [
                        "free_group_begin",
                        SEND,
                        ("release", "r0", True),
                        "free_group_end",
                    ],
                )

    def test_decode_releases_before_an_auxiliary_consumer(self):
        log = _run(
            SchedulerBatchResultProcessor,
            decode_reqs=[_decode_req("r0", 2)],
            auxiliary=True,
        )
        self.assertEqual(
            log,
            [
                "free_group_begin",
                ("release", "r0", True),
                "consume",
                SEND,
                "free_group_end",
            ],
        )


class TestPrebuiltFirstToken(CustomTestCase):
    def test_running_requests_send_the_prefill_token_only_at_admission(self):
        """A request that finishes at admission is sent there in both modes; a
        running one's prefill token goes out at admission only with "admission",
        and otherwise waits for its first decode output."""
        for mode, sent in (("admission", ["r0", "r1"]), ("first_decode", ["r0"])):
            with self.subTest(mode=mode):
                reqs = [_req("r0", 1), _req("r1")]
                for req in reqs:
                    req.output_ids.append(7)
                streamer = Mock()
                processor = SchedulerBatchResultProcessor(
                    **_processor_kwargs(
                        request_retirer=Mock(),
                        output_streamer=streamer,
                    )
                )
                batch = ScheduleBatch(
                    reqs=reqs, spec_algorithm=SpeculativeAlgorithm.NONE
                )
                with get_context().override_server_args(
                    disaggregation_mode="decode",
                    disaggregation_decode_enable_radix_cache=False,
                    disaggregation_decode_first_token_stream=mode,
                ):
                    processor.process_batch_result_prebuilt(batch)
                (stream_reqs, _), _ = streamer.stream_output.call_args
                self.assertEqual([req.rid for req in stream_reqs], sent)

    def test_finished_request_is_sent_before_its_release(self):
        log = []
        retirer = Mock()
        retirer.release.side_effect = lambda req, *, checkpoint: log.append(
            ("release", req.rid, checkpoint)
        )
        streamer = Mock()
        streamer.stream_output.side_effect = lambda *args: log.append(SEND)
        processor = SchedulerBatchResultProcessor(
            **_processor_kwargs(
                request_retirer=retirer,
                output_streamer=streamer,
            )
        )
        req = _req("r0", 1)
        req.output_ids.append(7)
        batch = ScheduleBatch(reqs=[req], spec_algorithm=SpeculativeAlgorithm.NONE)
        with get_context().override_server_args(
            disaggregation_mode="decode",
            disaggregation_decode_enable_radix_cache=False,
        ):
            processor.process_batch_result_prebuilt(batch)
        self.assertEqual(log, [SEND, ("release", "r0", True)])


def _running_req(cache, start):
    """A request whose prefill of ``PROMPT`` tokens ran and that decodes on."""
    tokens = array("q", range(start, start + PROMPT))
    params = SamplingParams(max_new_tokens=8)
    params.normalize(None)
    req = Req(f"r{start}", "", tokens, params)
    pool = cache.req_to_token_pool
    allocator = cache.token_to_kv_pool_allocator
    acquire_rows(pool, allocator.state, [req])
    pool.write((req.kv.req_pool_idx, slice(0, PROMPT)), allocator.alloc(PROMPT))
    req.kv.kv_committed_len = req.kv.kv_allocated_len = PROMPT
    req.full_untruncated_fill_ids = array("q", tokens)
    req.extend_end = PROMPT
    req.last_node = cache.root_node_handle()
    return req


def _stream(cache, req, *, publishes_prompt):
    """Run ``req`` as a streaming session's turn on the slot holding its
    record: the first turn (``publishes_prompt``) or a later one."""
    sid = f"session-{req.rid}"
    req.session = SimpleNamespace(session_id=sid, streaming=True)
    slot = SessionSlot(kv=req.kv, publishes_prompt=publishes_prompt)
    cache.session._lock_to_slot(req, slot)
    cache.session.slots[sid] = slot


def _process_prefill(cache, allocator, reqs, *, lease, spies=()):
    """Process one prefill result of ``reqs``, its checkpoints' state slots
    leased (``lease``) or taken one per request, with the patchers ``spies``
    active. Returns the state band's takes and the spies' mocks."""
    processor = SchedulerBatchResultProcessor(
        **_processor_kwargs(
            token_to_kv_pool_allocator=allocator,
            tree_cache=cache,
            request_retirer=release_only_retirer(tree_cache=cache),
            output_streamer=Mock(),
        )
    )
    batch = ScheduleBatch(reqs=reqs, spec_algorithm=SpeculativeAlgorithm.NONE)
    slots = allocator.state_slots
    with ExitStack() as stack:
        if not lease:
            stack.enter_context(
                patch.object(
                    UnifiedRadixCache,
                    "lease_checkpoint_state_slots",
                    lambda self, reqs: nullcontext(),
                )
            )
        take = stack.enter_context(patch.object(slots, "_take", wraps=slots._take))
        stack.enter_context(
            patch(f"{BRP}.get_memory", lambda: SimpleNamespace(enable_hisparse=False))
        )
        mocks = [stack.enter_context(spy) for spy in spies]
        processor.process_batch_result_prefill(batch, _result(batch))
    return [c.args for c in take.call_args_list], mocks


def _checkpoint_batch(*, lease, spare_slots=None, level=3, turns=(None, None)):
    """Process one prefill result of requests that decode on over a unified
    state pool, so each is checkpointed at hybrid cache checkpoint level
    ``level``; ``spare_slots`` leaves only that many state slots free. Each of
    ``turns`` makes one request: ``None`` an ordinary one, ``"first"`` or
    ``"later"`` a streaming session's first or a later turn. Returns the state
    band's takes, per request what the tree holds for it, and the free slots."""
    setup_allocator_context()
    _, allocator, cache = build_mamba_cache(page_size=1)
    cache.components[ComponentType.MAMBA].checkpoints_level = level
    reqs = [_running_req(cache, 100 * (i + 1)) for i in range(len(turns))]
    for req, turn in zip(reqs, turns):
        if turn is not None:
            _stream(cache, req, publishes_prompt=turn == "first")
    slots = allocator.state_slots
    if spare_slots is not None:
        held = []
        while (slot := slots.alloc(1)) is not None:
            held.append(slot)
        slots.free(torch.cat(held[:spare_slots]))
    takes, _ = _process_prefill(cache, allocator, reqs, lease=lease)
    tree = []
    for req in reqs:
        match = cache.match_prefix(
            MatchPrefixParams(key=RadixKey(req.origin_input_ids))
        )
        value = cache.tree_core.get_component_device_value(
            match.last_device_node, ComponentType.MAMBA
        )
        tree.append(
            (
                req.kv.cache_protected_len,
                match.device_prefix_len,
                None if value is None else value.tolist(),
            )
        )
    return takes, tree, slots.available_size()


def _checkpoints_after_releases(*, lease):
    """One prefill result of four requests over an arena with no room for a
    state slot where the bands stand, while the full band has interior holes
    a relief could pack: the first two abort, so their releases, queued
    first, free a state slot each, and the last two decode on and are
    checkpointed, each taking a slot. Returns the state band's takes, the
    packs and page moves the flush made, and the units each band holds."""
    setup_allocator_context()
    _, allocator, cache = build_mamba_cache(page_size=1, state_slots=16)
    cache.components[ComponentType.MAMBA].checkpoints_level = 3
    reqs = [_running_req(cache, 100 * (i + 1)) for i in range(4)]
    for req in reqs[:2]:
        req.return_sampling_mask = True
    slots = allocator.state_slots
    pages = []
    while (taken := allocator.alloc(4)) is not None:
        pages.append(taken)
    while slots.alloc(1) is not None:
        pass
    while (taken := allocator.alloc(4)) is not None:
        pages.append(taken)
    for taken in pages[1:5]:
        allocator.free(taken)
    state = allocator.mamba_allocator.sub_pool_name
    # Two slots fit only through a relief, which moves token pages.
    assert slots.slots_fit(2) and allocator.plan_in_place({state: 1}) is None
    takes, (packs, moves) = _process_prefill(
        cache,
        allocator,
        reqs,
        lease=lease,
        spies=(
            patch.object(
                Band, "pack_on_device", autospec=True, side_effect=Band.pack_on_device
            ),
            patch.object(
                Band, "_move_pages", autospec=True, side_effect=Band._move_pages
            ),
        ),
    )
    assert [req.finished() for req in reqs] == [True, True, False, False]
    return (
        takes,
        packs.call_count,
        sum(int(c.args[1].numel()) for c in moves.call_args_list),
        {
            name: allocator.held_units(name)
            for name in (state, allocator.full_attn_allocator.sub_pool_name)
        },
    )


class TestCheckpointStateSlots(CustomTestCase):
    def test_a_batch_of_checkpoints_takes_its_state_slots_once(self):
        """Each request a prefill checkpoints takes a state slot for the tree's
        copy of its state; a batch's slots come from one take of the state band,
        and the tree ends as with one take per request, the same slots
        included."""
        takes, tree, available = _checkpoint_batch(lease=True)
        self.assertEqual(takes, [(2,)])
        per_request = _checkpoint_batch(lease=False)
        self.assertEqual(per_request[0], [(1,)] * 2)
        self.assertEqual((tree, available), per_request[1:])
        self.assertTrue(all(value is not None for _, _, value in tree))

    def test_short_state_slots_are_taken_one_by_one(self):
        """With a slot for one of the two, nothing is taken ahead: each
        request takes its own, and the one left short is checkpointed without
        a state, as with one take per request."""
        takes, tree, available = _checkpoint_batch(lease=True, spare_slots=1)
        self.assertEqual(
            (takes, tree, available),
            _checkpoint_batch(lease=False, spare_slots=1),
        )
        self.assertEqual(sum(value is not None for _, _, value in tree), 1)

    def test_deferred_checkpoints_lease_no_state_slot(self):
        """Below checkpoint level 3 a running request away from a branching
        point publishes no state, so its checkpoint takes no slot and the batch
        leases none, as with one take per request."""
        takes, tree, available = _checkpoint_batch(lease=True, level=2)
        self.assertEqual(takes, [])
        self.assertEqual(
            (takes, tree, available), _checkpoint_batch(lease=False, level=2)
        )

    def test_a_mixed_batch_counts_only_tree_checkpoints(self):
        """A streaming turn after the first checkpoints into its session, not
        the tree, and takes no slot; beside it an ordinary request's checkpoint
        is the only one, so nothing is leased and it takes its own slot."""
        turns = (None, "later")
        takes, tree, available = _checkpoint_batch(lease=True, turns=turns)
        self.assertEqual(takes, [(1,)])
        self.assertEqual(
            (takes, tree, available), _checkpoint_batch(lease=False, turns=turns)
        )

    def test_a_lease_moves_no_page_the_queued_releases_make_needless(self):
        """When the slots fit only by packing another band, nothing is leased:
        the releases queued before the checkpoints free the slots they take,
        so, as with one take per request, no band is packed and no page moves."""
        per_request = _checkpoints_after_releases(lease=False)
        self.assertEqual(per_request[:3], ([(1,), (1,)], 0, 0))
        self.assertEqual(_checkpoints_after_releases(lease=True), per_request)


if __name__ == "__main__":
    unittest.main()
