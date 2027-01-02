"""SchedulerBatchResultProcessor._flush_prefill: a generation prefill's per-request
KV calls are queued and run in order after the send, inside one free group. A PD
decode admission sends the first token per --disaggregation-decode-first-token-stream."""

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
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_pp_mixin import PPBatchMetadata
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.kv.alloc.band import Band
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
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


def _run(cls, *, hisparse=False, decode_reqs=None, auxiliary=False):
    """One prefill result (or a decode step over ``decode_reqs``) through ``cls``;
    returns the log of KV calls, free group, auxiliary output and send."""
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
    mamba = cache.components[ComponentType.MAMBA]
    mamba.checkpoints_level = level
    mamba.publishes_prompt_end = False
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


class _AcceptAllGrammar:
    """Grammar stub that accepts every token ID (including fallback token 0)."""

    def __init__(self):
        self.accepted = []
        self.finished = False

    def accept_token(self, token_id: int) -> None:
        self.accepted.append(token_id)

    def is_terminated(self) -> bool:
        return False


class TestEmptySamplingRowAbort(CustomTestCase):
    """All-masked rows abort before emitting any token even when return_sampling_mask
    is off and the active grammar would have accepted fallback token 0."""

    def _make_processor_and_log(self):
        log = []
        allocator = Mock()
        streamer = Mock()
        kwargs = _processor_kwargs(
            token_to_kv_pool_allocator=allocator,
            tree_cache=SimpleNamespace(
                lease_checkpoint_state_slots=lambda reqs: nullcontext(),
                supports_swa=lambda: False,
                supports_prefix_sharing=lambda: False,
                supports_mamba=lambda: False,
                request_mamba_only=False,
            ),
            hisparse_coordinator=None,
            request_retirer=release_only_retirer(
                tree_cache=Mock(), hisparse_coordinator=None
            ),
            output_streamer=streamer,
            beam_coordinator=Mock(),
            metrics_reporter=Mock(num_generated_tokens=0, forward_ct_decode=0),
        )
        return SchedulerBatchResultProcessor(**kwargs), log

    def test_prefill_aborts_empty_row_without_emitting_fallback_token(self):
        req_empty = _req("r_empty", max_new_tokens=8, mask=False)
        req_empty.grammar = _AcceptAllGrammar()
        req_ok = _req("r_ok", max_new_tokens=8, mask=False)
        req_ok.grammar = _AcceptAllGrammar()
        batch = ScheduleBatch(
            reqs=[req_empty, req_ok],
            forward_mode=ForwardMode.EXTEND,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        batch.has_grammar = True
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None,
                empty_sampling_rows=torch.tensor([1, 0], dtype=torch.uint8),
            ),
            next_token_ids=torch.tensor([0, 9], dtype=torch.int32),
        )
        processor, log = self._make_processor_and_log()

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
            patch(f"{BRP}.get_memory", lambda: SimpleNamespace(enable_hisparse=False)),
        ):
            resolved = processor.resolve_output_ids(result, batch)
            processor.process_batch_result_prefill(batch, result)

        self.assertEqual(resolved, [[], [9]])
        self.assertEqual(req_empty.output_ids, [])
        self.assertEqual(req_empty.grammar.accepted, [])
        self.assertIsInstance(req_empty.finished_reason, FINISH_ABORT)
        self.assertEqual(req_empty.finished_reason.status_code, 500)
        self.assertEqual(req_ok.output_ids, [9])
        self.assertEqual(req_ok.grammar.accepted, [9])
        self.assertIn(("release", "r_empty", False), log)
        self.assertIn(("checkpoint", "r_ok"), log)

    def test_decode_aborts_empty_row_without_emitting_fallback_token(self):
        req_empty = _decode_req("r_empty", max_new_tokens=8)
        req_empty.grammar = _AcceptAllGrammar()
        req_ok = _decode_req("r_ok", max_new_tokens=8)
        req_ok.grammar = _AcceptAllGrammar()
        batch = ScheduleBatch(
            reqs=[req_empty, req_ok],
            forward_mode=ForwardMode.DECODE,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        batch.has_grammar = True
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None,
                empty_sampling_rows=torch.tensor([1, 0], dtype=torch.uint8),
            ),
            next_token_ids=torch.tensor([0, 9], dtype=torch.int32),
        )
        processor, log = self._make_processor_and_log()

        with (
            published_topology(),
            patch(
                f"{RETIRER}.release_kv_cache",
                lambda req, tree, *, checkpoint: log.append(
                    ("release", req.rid, checkpoint)
                ),
            ),
        ):
            resolved = processor.resolve_output_ids(result, batch)
            processor.process_batch_result_decode(batch, result)

        self.assertEqual(resolved, [[], [9]])
        self.assertEqual(req_empty.output_ids, [7])
        self.assertEqual(req_empty.grammar.accepted, [])
        self.assertTrue(req_empty.grammar.finished)
        self.assertIsInstance(req_empty.finished_reason, FINISH_ABORT)
        self.assertEqual(req_empty.finished_reason.status_code, 500)
        self.assertEqual(req_ok.output_ids, [7, 9])
        self.assertEqual(req_ok.grammar.accepted, [9])
        self.assertIn(("release", "r_empty", False), log)

    def test_spec_decode_emit_before_retire_bails_out_on_empty_row_and_aborts(self):
        req_empty = _decode_req("r_empty", max_new_tokens=8)
        req_empty.grammar = _AcceptAllGrammar()
        req_ok = _decode_req("r_ok", max_new_tokens=8)
        req_ok.grammar = _AcceptAllGrammar()
        batch = ScheduleBatch(
            reqs=[req_empty, req_ok],
            forward_mode=ForwardMode.DECODE,
            spec_algorithm=SpeculativeAlgorithm.EAGLE,
        )
        batch.has_grammar = True
        copy_done = Mock()
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None,
                empty_sampling_rows=torch.tensor([1, 0], dtype=torch.uint8),
            ),
            next_token_ids=torch.tensor([0, 0, 9, 10], dtype=torch.int32),
            accept_lens=torch.tensor([1, 2], dtype=torch.int32),
            speculative_num_draft_tokens=2,
            copy_done=copy_done,
        )
        processor, log = self._make_processor_and_log()

        with (
            published_topology(),
            patch(
                f"{RETIRER}.release_kv_cache",
                lambda req, tree, *, checkpoint: log.append(
                    ("release", req.rid, checkpoint)
                ),
            ),
        ):
            self.assertTrue(processor._can_emit_before_retire(result, batch))
            processor.emit_decode_output(result, batch)
            copy_done.synchronize.assert_called_once()
            self.assertFalse(result.output_emitted)
            processor.output_streamer.stream_output.assert_not_called()
            self.assertEqual(req_empty.output_ids, [7])
            self.assertEqual(req_ok.output_ids, [7])

            processor.process_batch_result_decode(batch, result)

        self.assertEqual(result.output_ids, [[], [9, 10]])
        self.assertEqual(req_empty.output_ids, [7])
        self.assertEqual(req_empty.grammar.accepted, [])
        self.assertEqual(req_empty.kv.kv_committed_len, PROMPT)
        self.assertTrue(req_empty.grammar.finished)
        self.assertIsInstance(req_empty.finished_reason, FINISH_ABORT)
        self.assertEqual(req_empty.finished_reason.status_code, 500)
        self.assertEqual(req_ok.output_ids, [7, 9, 10])
        self.assertEqual(req_ok.grammar.accepted, [9, 10])
        self.assertEqual(req_ok.kv.kv_committed_len, PROMPT + 2)
        self.assertIn(("release", "r_empty", False), log)
        processor.output_streamer.stream_output.assert_called_once()

    def test_spec_decode_emit_before_retire_streams_early_when_all_rows_non_empty(self):
        req_a = _decode_req("r_a", max_new_tokens=8)
        req_a.grammar = _AcceptAllGrammar()
        req_b = _decode_req("r_b", max_new_tokens=8)
        req_b.grammar = _AcceptAllGrammar()
        batch = ScheduleBatch(
            reqs=[req_a, req_b],
            forward_mode=ForwardMode.DECODE,
            spec_algorithm=SpeculativeAlgorithm.EAGLE,
        )
        batch.has_grammar = True
        copy_done = Mock()
        result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None,
                empty_sampling_rows=torch.tensor([0, 0], dtype=torch.uint8),
            ),
            next_token_ids=torch.tensor([8, 0, 9, 10], dtype=torch.int32),
            accept_lens=torch.tensor([1, 2], dtype=torch.int32),
            speculative_num_draft_tokens=2,
            copy_done=copy_done,
        )
        processor, _ = self._make_processor_and_log()

        with published_topology():
            processor.emit_decode_output(result, batch)

        copy_done.synchronize.assert_called_once()
        self.assertTrue(result.output_emitted)
        processor.output_streamer.stream_output.assert_called_once()
        self.assertEqual(req_a.output_ids, [7, 8])
        self.assertEqual(req_a.grammar.accepted, [8])
        self.assertEqual(req_b.output_ids, [7, 9, 10])
        self.assertEqual(req_b.grammar.accepted, [9, 10])

    def test_pp_prep_batch_result_preserves_empty_sampling_rows_without_logprobs(self):
        raw_result = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None,
                empty_sampling_rows=torch.tensor([1, 0], dtype=torch.uint8),
            ),
            next_token_ids=torch.tensor([0, 9], dtype=torch.int32),
        )
        pp_batch = SimpleNamespace(
            spec_algorithm=SpeculativeAlgorithm.NONE,
            return_logprob=False,
            req_pool_indices=torch.tensor([0, 1]),
            req_pool_indices_cpu=torch.tensor([0, 1]),
            input_ids=torch.tensor([5, 6]),
        )
        tensors = Scheduler._pp_prepare_tensor_dict(
            object.__new__(Scheduler), raw_result, pp_batch
        )
        receiver = object.__new__(Scheduler)
        receiver.pp_group = SimpleNamespace(is_first_rank=True)
        receiver.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(sampling_observer=None)
        )
        receiver.future_map = SimpleNamespace(stash=Mock())
        output_result = Scheduler._pp_prep_batch_result(
            receiver,
            pp_batch,
            PPBatchMetadata(can_run_cuda_graph=True),
            PPProxyTensors(tensors),
        )

        self.assertIsNotNone(output_result.logits_output)
        self.assertTrue(
            torch.equal(
                output_result.logits_output.empty_sampling_rows,
                torch.tensor([1, 0], dtype=torch.uint8),
            )
        )

        req_empty = _decode_req("r_empty", max_new_tokens=8)
        req_empty.grammar = _AcceptAllGrammar()
        req_ok = _decode_req("r_ok", max_new_tokens=8)
        req_ok.grammar = _AcceptAllGrammar()
        decode_batch = ScheduleBatch(
            reqs=[req_empty, req_ok],
            forward_mode=ForwardMode.DECODE,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        decode_batch.has_grammar = True
        processor, log = self._make_processor_and_log()

        with (
            published_topology(),
            patch(
                f"{RETIRER}.release_kv_cache",
                lambda req, tree, *, checkpoint: log.append(
                    ("release", req.rid, checkpoint)
                ),
            ),
        ):
            processor.process_batch_result_decode(decode_batch, output_result)

        self.assertEqual(req_empty.output_ids, [7])
        self.assertEqual(req_empty.grammar.accepted, [])
        self.assertIsInstance(req_empty.finished_reason, FINISH_ABORT)
        self.assertEqual(req_empty.finished_reason.status_code, 500)
        self.assertEqual(req_ok.output_ids, [7, 9])
        self.assertEqual(req_ok.grammar.accepted, [9])
        self.assertIn(("release", "r_empty", False), log)


if __name__ == "__main__":
    unittest.main()
