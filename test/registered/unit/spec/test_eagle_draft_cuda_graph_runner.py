"""Regression test for EAGLE draft CUDA graph seq_lens_sum padding.

This is a white-box unit test: it constructs a bare ``EAGLEDraftCudaGraphRunner``
via ``__new__`` and stubs the fields/methods that ``execute()`` touches, so the
padding bookkeeping can be exercised on CPU without a captured CUDA graph. It is
therefore coupled to ``execute()``'s internals and may need updating when that
method changes -- that coupling is intentional and the price of testing the
padding path in isolation.

The contract under test is the invariant ``seq_lens_sum == seq_lens.sum()``:
while the runner pads ``raw_bs`` up to a captured ``bs`` with fake rows, the
draft attention backends read ``seq_lens_sum`` to size/slice draft kv_indices,
so it must stay consistent with the padded ``seq_lens`` they are handed -- and
the raw value must be restored once replay finishes.
"""

import unittest
from dataclasses import fields
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling import sampling_params_pool as sp_pool
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import eagle_draft_cuda_graph_runner as draft_graph
from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
    _GREEDY_VARIANT,
    _NO_DSA_SEED_VARIANT,
    EAGLEDraftCudaGraphRunner,
)
from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
    EAGLEDraftExtendCudaGraphRunner,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=13, suite="base-a-test-cpu")

CAPTURE_BS = 4
SEQ_LEN_FILL_VALUE = 1
NUM_STEPS = 3

# A megakernel's graph variants of the batch sizes it serves; select reads host state.
# (variants offered, the requests' KV lengths, the lower bound, the label replayed):
# a batch of the size the megakernel serves (1) replays what select picks; a batch of
# another size, or a runner offered none, replays the unlabeled graph


def _extend_runner(raw_bs, *, keep_hidden_in_place=False):
    """A bare draft-extend runner of capture sizes 1 and 2, as execute() reads it, and
    a forward batch of raw_bs requests three rows wide."""
    width = 3
    rows = 2 * width
    runner = EAGLEDraftExtendCudaGraphRunner.__new__(EAGLEDraftExtendCudaGraphRunner)
    runner.deepep_adapter = SimpleNamespace(replay=lambda: None)
    runner.buffers = SimpleNamespace(
        input_ids=torch.zeros(rows, dtype=torch.int64),
        seq_lens=torch.zeros(2, dtype=torch.int64),
        out_cache_loc=torch.zeros(rows, dtype=torch.int64),
        positions=torch.zeros(rows, dtype=torch.int64),
        req_pool_indices=torch.zeros(2, dtype=torch.int64),
        num_correct_drafts=torch.zeros(2, dtype=torch.int32),
        num_accept_tokens=torch.zeros(2, dtype=torch.int32),
        extend_seq_lens=torch.zeros(2, dtype=torch.int32),
        select_index=torch.zeros(2, dtype=torch.int64),
        mamba_track_indices=None,
        hidden_states=torch.zeros((rows, 2)),
        seq_lens_cpu=torch.zeros(2, dtype=torch.int64),
    )
    runner.require_mlp_tp_gather = runner.require_gathered_buffer = False
    runner.keep_hidden_in_place = keep_hidden_in_place
    runner._prepared_next_draft = runner._copy_plans = False
    runner.in_graph_metadata_prep_done = None
    runner.kv_reuse_guard = None
    runner._runtime_optimization = False
    runner._pd_reuse_needs_full_replay = False
    runner._planned_inputs = {}
    runner.captured_req_width, runner.capture_bs = width, [1, 2]
    runner.seq_len_fill_value = 1
    runner.extend_seq_lens_cpu = [width] * 2
    runner.forward_mode = ForwardMode.DRAFT_EXTEND_V2
    runner.model_runner = SimpleNamespace(
        model_config=SimpleNamespace(model_is_mrope=False),
        device_timer=None,
        canary_manager=None,
    )
    runner.draft_extend_attn_backend = SimpleNamespace(
        init_forward_metadata_out_graph=lambda fb_view: None,
        shared_read_ends=lambda mode: SharedReadEnds.UNKNOWN,
    )
    num_tokens = raw_bs * width
    forward_batch = SimpleNamespace(
        batch_size=raw_bs,
        input_ids=torch.zeros(num_tokens, dtype=torch.int64),
        seq_lens=torch.full((raw_bs,), 12),
        out_cache_loc=torch.zeros(num_tokens, dtype=torch.int64),
        positions=torch.zeros(num_tokens, dtype=torch.int64),
        req_pool_indices=torch.ones(raw_bs, dtype=torch.int64),
        mrope_positions=None,
        extend_seq_lens=torch.full((raw_bs,), width, dtype=torch.int32),
        mamba_track_indices=None,
        seq_lens_cpu=None,
        extend_seq_lens_cpu=[width] * raw_bs,
        seq_lens_sum=None,
        out_cache_loc_virtual=None,
        iteration_ids=None,
        iteration_cols=None,
        spec_info=SimpleNamespace(
            num_correct_drafts=torch.zeros(raw_bs, dtype=torch.int32),
            num_accept_tokens=torch.ones(raw_bs, dtype=torch.int32),
            hidden_states=torch.zeros((num_tokens, 2)),
        ),
    )
    select_index = torch.arange(raw_bs) * width + width - 1
    return runner, forward_batch, select_index


class _RecordingDraftBackend:
    """Records ``(batch_size, seq_lens_sum, seq_lens)`` at every point the runner
    asks for replay metadata, so a test can check they stay consistent.

    The same recorder is also invoked from the stubbed graph replay, so both the
    metadata-build and the graph-replay phases are observed.
    """

    def __init__(self):
        self.observations = []
        self.replayed_keys = []

    def init_forward_metadata_out_graph(self, forward_batch):
        self.observe("metadata_build", forward_batch)

    def observe(self, phase, forward_batch):
        seq_lens = forward_batch.seq_lens
        self.observations.append(
            SimpleNamespace(
                phase=phase,
                batch_size=forward_batch.batch_size,
                seq_lens_sum=forward_batch.seq_lens_sum,
                seq_lens=None if seq_lens is None else seq_lens.clone(),
            )
        )


class TestEagleDraftCudaGraphRunner(CustomTestCase):
    def test_relay_outputs_survive_other_runners_sharing_input_buffers(self):
        from sglang.srt.model_executor import input_buffers

        def buffers():
            values = dict.fromkeys(
                f.name for f in fields(draft_graph.EagleDraftInputBuffers)
            )
            values.update(
                topk_index=torch.zeros((4, 1), dtype=torch.int64),
                topk_p=torch.ones((4, 1)),
                hidden_states=torch.zeros((4, 8)),
            )
            return draft_graph.EagleDraftInputBuffers(**values)

        with (
            patch.object(input_buffers, "_forward_input_buffer_pool", {}),
            patch.object(draft_graph, "spec_relay_bypass_enabled", return_value=True),
            patch.object(
                draft_graph, "get_parallel", return_value=SimpleNamespace(moe_ep_size=1)
            ),
        ):
            relay = buffers()
            relay.share_buffers(exclude=draft_graph._relay_private_inputs())
            other = buffers()
            other.share_buffers()
            for name in ("topk_index", "topk_p", "hidden_states"):
                source, target = getattr(relay, name), getattr(other, name)
                source.fill_(7)
                target.zero_()
                self.assertTrue(torch.all(source == 7), name)
                self.assertNotEqual(source.data_ptr(), target.data_ptr(), name)

    def setUp(self):
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def _build_runner(self, backend, graph_output=None, max_bs=CAPTURE_BS):
        runner = EAGLEDraftCudaGraphRunner.__new__(EAGLEDraftCudaGraphRunner)
        runner.deepep_adapter = SimpleNamespace(replay=lambda: None)
        runner.buffers = SimpleNamespace(
            seq_lens=torch.empty(max_bs, dtype=torch.int32),
            out_cache_loc=torch.empty(max_bs * NUM_STEPS, dtype=torch.int64),
            positions=torch.empty(max_bs, dtype=torch.int64),
            rids_int=None,
            bootstrap_room_ids_int=None,
            topk_p=torch.empty(max_bs, 1, dtype=torch.float32),
            topk_index=torch.empty(max_bs, 1, dtype=torch.int64),
            draft_probs=None,
            hidden_states=torch.empty(max_bs, 2, dtype=torch.float32),
            req_pool_indices=torch.empty(max_bs, dtype=torch.int32),
            seq_lens_cpu=torch.empty(max_bs, dtype=torch.int32),
            dsa_seed_topk=None,
        )
        runner.capture_bs = [1, max_bs]
        runner.captured_req_width = 1
        runner.speculative_num_steps = NUM_STEPS
        runner.seq_len_fill_value = SEQ_LEN_FILL_VALUE
        runner.require_mlp_tp_gather = False
        runner.require_gathered_buffer = False
        runner.model_runner = SimpleNamespace(
            model_config=SimpleNamespace(vocab_size=8, model_is_mrope=False),
            server_args=SimpleNamespace(speculative_use_rejection_sampling=False),
            device_timer=None,
            draft_attn_backend=backend,
        )
        runner.draft_attn_backend = backend
        runner._postprocess_output_to_raw_bs = lambda out, raw_bs: out

        def replay_graph_stub(shape_key, forward_batch):
            # Observe again during graph replay to catch a premature restore.
            backend.replayed_keys.append(shape_key)
            backend.observe("graph_replay", forward_batch)
            return graph_output

        runner._replay_graph = replay_graph_stub
        return runner

    def _build_forward_batch(self, seq_lens, seq_lens_sum):
        raw_bs = len(seq_lens)
        return SimpleNamespace(
            batch_size=raw_bs,
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
            seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
            seq_lens_sum=seq_lens_sum,
            out_cache_loc=torch.arange(raw_bs * NUM_STEPS, dtype=torch.int64),
            positions=torch.arange(raw_bs, dtype=torch.int64),
            req_pool_indices=torch.arange(raw_bs, dtype=torch.int32),
            rids_int=None,
            bootstrap_room_ids_int=None,
            sampling_info=None,
            spec_info=SimpleNamespace(
                topk_p=torch.ones(raw_bs, 1, dtype=torch.float32),
                topk_index=torch.zeros(raw_bs, 1, dtype=torch.int64),
                draft_probs=None,
                hidden_states=torch.zeros(raw_bs, 2, dtype=torch.float32),
            ),
        )

    def _execute_and_observe(self, seq_lens, seq_lens_sum):
        backend = _RecordingDraftBackend()
        runner = self._build_runner(backend)
        forward_batch = self._build_forward_batch(seq_lens, seq_lens_sum)
        runner.execute(forward_batch)
        # Both the metadata build and the graph replay must have been observed.
        self.assertEqual(
            [observation.phase for observation in backend.observations],
            ["metadata_build", "graph_replay"],
        )
        return backend, forward_batch

    def test_draft_extend_shared_read_fence_and_kv_reuse(self):
        cases = (
            # External markers let shared reads finish before KV writes.
            (SharedReadEnds.IN_REPLAY, True, False, True, "marker", True),
            # Devices without external events wait until replay completes.
            (SharedReadEnds.IN_REPLAY, False, False, True, "event", False),
            (SharedReadEnds.PRE_REPLAY, False, False, True, "event", True),
            # An allocator without guarded reuse cannot release the WAR fence early.
            (SharedReadEnds.IN_REPLAY, True, True, False, "event", False),
            (SharedReadEnds.PRE_REPLAY, False, True, False, "event", False),
            # UNKNOWN includes a hybrid backend with an unaudited GDN child.
            (SharedReadEnds.UNKNOWN, True, False, True, None, False),
        )
        for declared, marker, full_replay, guarded, published, kv_pending in cases:
            with self.subTest(
                declared=declared, marker=marker, full_replay=full_replay
            ):
                runner, forward_batch, select_index = _extend_runner(1)
                runner._runtime_optimization = True
                runner._pd_reuse_needs_full_replay = full_replay
                marker_event = object() if marker else None
                runner.in_graph_metadata_prep_done = marker_event
                runner.model_runner.shared_read_done_event = object()
                runner.draft_extend_attn_backend.shared_read_ends = lambda fm: declared
                order, guards = [], []

                def new_event():
                    return SimpleNamespace(record=lambda: order.append("event"))

                runner.device_module = SimpleNamespace(Event=new_event)
                runner.kv_reuse_guard = (
                    SimpleNamespace(set_reuse_guard_event=guards.append)
                    if guarded
                    else None
                )
                out = SimpleNamespace(
                    next_token_logits=torch.zeros((2, 4)),
                    hidden_states=torch.zeros((2, 2)),
                )
                runner._replay_graph = lambda key, fb: order.append("replay") or out
                runner.execute(forward_batch, select_index)
                read_done = runner.model_runner.shared_read_done_event
                if published is None:
                    self.assertIsNone(read_done)
                elif published == "marker":
                    self.assertIs(read_done, marker_event)
                else:
                    self.assertIsNotNone(read_done)
                    self.assertIsNot(read_done, marker_event)
                if guarded:
                    self.assertEqual(len(guards), 1)
                    self.assertEqual(guards[0] is not None, kv_pending)
                if declared is SharedReadEnds.PRE_REPLAY and not full_replay:
                    self.assertEqual(order, ["event", "replay", "event"])
                elif published == "event" or kv_pending:
                    self.assertEqual(order, ["replay", "event"])
                else:
                    self.assertEqual(order, ["replay"])

    def test_kv_canary_fences_draft_extend_after_its_resolve(self):
        """Draft extend must finish resolving rows before publishing its marker."""
        cases = (
            # Backend read end, post-forward read, event handed to the scheduler.
            (SharedReadEnds.IN_REPLAY, False, "marker"),
            # A pre-replay backend's draft-extend graph records no marker.
            (SharedReadEnds.PRE_REPLAY, False, "after replay"),
            (SharedReadEnds.IN_REPLAY, True, None),
            (SharedReadEnds.PRE_REPLAY, True, None),
        )
        for declared, reads_after, published in cases:
            with self.subTest(declared=declared, reads_after=reads_after):
                runner, forward_batch, select_index = _extend_runner(1)
                order = []
                runner.model_runner.canary_manager = SimpleNamespace(
                    snapshot=lambda fb: order.append("snapshot"),
                    resolve=lambda fb, backend: order.append("resolve"),
                    reads_shared_tables_after_forward=reads_after,
                )
                runner._runtime_optimization = True
                backend = runner.draft_extend_attn_backend
                backend.shared_read_ends = lambda fm: declared
                backend.init_forward_metadata_in_graph = lambda fb: order.append(
                    "metadata"
                )
                runner.backend = SimpleNamespace(supports_shared_read_events=True)
                runner.device_module = SimpleNamespace(
                    is_current_stream_capturing=lambda: True,
                    Event=lambda: SimpleNamespace(record=lambda: order.append("event")),
                )
                marker_event = SimpleNamespace(record=lambda: order.append("marker"))
                if declared is SharedReadEnds.IN_REPLAY:
                    runner.in_graph_metadata_prep_done = marker_event
                runner._prepare_capture_forward(backend, forward_batch)
                expected = ["snapshot", "metadata", "resolve"]
                if declared is SharedReadEnds.IN_REPLAY:
                    expected.append("marker")
                self.assertEqual(order, expected)
                order.clear()
                out = SimpleNamespace(
                    next_token_logits=torch.zeros((2, 4)),
                    hidden_states=torch.zeros((2, 2)),
                )
                runner._replay_graph = lambda key, fb: order.append("replay") or out
                runner.execute(forward_batch, select_index)
                read_done = runner.model_runner.shared_read_done_event
                if published is None:
                    self.assertIsNone(read_done)
                    self.assertEqual(order, ["replay"])
                elif published == "marker":
                    self.assertIs(read_done, marker_event)
                    self.assertEqual(order, ["replay"])
                else:
                    self.assertIsNotNone(read_done)
                    self.assertIsNot(read_done, marker_event)
                    self.assertEqual(order, ["replay", "event"])

    def test_staged_drafts_wait_for_the_last_canary_read(self):
        from sglang.srt.speculative.multi_layer_eagle_worker_v2 import (
            MultiLayerEagleWorkerV2,
        )

        staged = []
        target_event, marker = object(), object()
        graph = SimpleNamespace(
            require_mlp_tp_gather=False,
            max_bs=8,
            disable_padding=False,
            stage_shared_reads=lambda **kw: staged.append(kw),
            runners=[SimpleNamespace(canary_read_done=None) for _ in range(NUM_STEPS)],
        )
        target = SimpleNamespace(
            decode_cuda_graph_runner=SimpleNamespace(
                in_graph_metadata_prep_done=object()
            ),
        )
        drafts = [
            SimpleNamespace(
                runner_ids=SimpleNamespace(
                    is_translating=False, plan=lambda **kw: None
                ),
            )
            for _ in range(NUM_STEPS)
        ]

        class StagedReads:
            _draft_extend_plan_for_decode = (
                MultiLayerEagleWorkerV2._draft_extend_plan_for_decode
            )
            _finish_staged_reads = MultiLayerEagleWorkerV2._finish_staged_reads

        worker = StagedReads()
        worker.cuda_graph_runner_for_draft_extend = graph
        worker.target_worker = SimpleNamespace(model_runner=target)
        worker.draft_runner_list = drafts
        worker.draft_extend_attn_backend_list = [
            SimpleNamespace(
                supports_draft_extend_metadata_staging=True,
                draft_extend_metadata_captured_in_graph=lambda: False,
            )
            for _ in drafts
        ]
        worker.topk = 1
        worker.speculative_num_draft_tokens = 4
        worker._compute_boundary_kv_locs_positions = lambda batch: (
            torch.zeros(8, dtype=torch.int64),
            None,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            seq_lens=torch.tensor([3, 4]),
            req_pool_indices=torch.tensor([1, 2]),
        )
        active = SimpleNamespace(reads_shared_tables_after_forward=False)
        late = SimpleNamespace(reads_shared_tables_after_forward=True)
        # Only a canary on the final draft can record a replacement marker.
        for target_canary, managers, last_marker, expected in (
            (None, (None, None, None), None, target_event),
            (active, (None, None, None), None, target_event),
            (active, (active, None, None), None, None),
            (active, (None, active, None), None, None),
            (active, (None, None, active), marker, marker),
            (active, (active, active, active), marker, marker),
            (active, (late, active, active), marker, None),
            (active, (active, active, active), None, None),
        ):
            with self.subTest(
                target=target_canary, drafts=managers, marker=last_marker
            ):
                target.canary_manager = target_canary
                target.shared_read_done_event = target_event
                for runner, manager in zip(drafts, managers):
                    runner.canary_manager = manager
                graph.runners[-1].canary_read_done = last_marker
                staged.clear()
                self.assertTrue(worker._draft_extend_plan_for_decode(batch))
                self.assertEqual(len(staged), 1)
                worker._finish_staged_reads()
                self.assertIs(target.shared_read_done_event, expected)

    def test_pp_tail_draft_invalidates_prior_draft_extend_read_done_event(self):
        """Under PP+EAGLE, draft_extend publishes shared_read_done_event before
        the PP tail draft reads req_to_token; the tail branch clears it first."""
        import contextlib
        from unittest import mock

        from sglang.srt.runtime_context import get_parallel
        from sglang.srt.speculative import eagle_worker_v2 as ew

        for pp_size, expect_cleared in ((1, False), (2, True)):
            with (
                self.subTest(pp_size=pp_size),
                get_parallel().override(pp_size=pp_size, pp_rank=pp_size - 1),
                mock.patch.object(
                    ew, "draft_scope", lambda *_: contextlib.nullcontext()
                ),
                mock.patch.object(
                    ew, "spec_stage_span", lambda *_: contextlib.nullcontext()
                ),
            ):
                prior_event = object()
                seen_at_tail_draft: list[object] = []
                draft_runner = SimpleNamespace(shared_read_done_event=None)

                def _extend(*args, **kwargs):
                    draft_runner.shared_read_done_event = prior_event

                def _draft(batch, with_topology=False):
                    seen_at_tail_draft.append(draft_runner.shared_read_done_event)
                    return (
                        SimpleNamespace(draft_token=torch.zeros(1)),
                        torch.zeros(1),
                        torch.zeros(1),
                    )

                worker = SimpleNamespace(
                    draft_runner=draft_runner,
                    draft_parallel_layout=None,
                    _draft_extend_for_decode=_extend,
                    draft=_draft,
                    _wait_for_fused_hicache_load=lambda batch: None,
                    activate_step_by_batch=lambda bs: None,
                    speculative_num_steps=1,
                    _post_verify_graphs=None,
                    last_shared_read_runner=draft_runner,
                    verify=lambda batch, pp_proxy_tensors=None: SimpleNamespace(
                        next_draft_input=SimpleNamespace(),
                        new_seq_lens=torch.tensor([4], dtype=torch.int32),
                    ),
                )
                verify_input = SimpleNamespace(
                    is_verify_input=lambda: True, iteration_ids=None
                )
                batch = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    is_extend_in_batch=False,
                    seq_lens=torch.tensor([3], dtype=torch.int32),
                    spec_info=verify_input,
                )
                ew.EAGLEWorkerV2.forward_batch_generation(worker, batch)
                if expect_cleared:
                    self.assertEqual(seen_at_tail_draft, [None])
                    self.assertIsNone(draft_runner.shared_read_done_event)
                else:
                    self.assertEqual(seen_at_tail_draft, [])
                    self.assertIs(draft_runner.shared_read_done_event, prior_event)

    def test_padded_replay_keeps_seq_lens_sum_consistent(self):
        # raw_bs=2 < CAPTURE_BS=4: the batch is padded with fake rows of length
        # SEQ_LEN_FILL_VALUE, so every observation must see seq_lens_sum equal to
        # the sum of the padded seq_lens it was handed.
        raw_seq_lens = [10, 11]
        num_fake_rows = CAPTURE_BS - len(raw_seq_lens)
        expected_padded_seq_lens = raw_seq_lens + [SEQ_LEN_FILL_VALUE] * num_fake_rows
        expected_padded_sum = sum(expected_padded_seq_lens)
        backend, forward_batch = self._execute_and_observe(
            raw_seq_lens, sum(raw_seq_lens)
        )

        for observation in backend.observations:
            # Padding actually happened (guards against "sum matches an
            # un-padded seq_lens" false negatives).
            self.assertEqual(observation.batch_size, CAPTURE_BS, msg=observation.phase)
            self.assertEqual(
                observation.seq_lens.tolist(),
                expected_padded_seq_lens,
                msg=observation.phase,
            )
            # The invariant the fix maintains, plus the independently-derived
            # expected value.
            self.assertEqual(
                observation.seq_lens_sum,
                int(observation.seq_lens.sum()),
                msg=observation.phase,
            )
            self.assertEqual(
                observation.seq_lens_sum, expected_padded_sum, msg=observation.phase
            )

        # The raw batch shape is restored once replay finishes.
        self.assertEqual(forward_batch.batch_size, len(raw_seq_lens))
        self.assertEqual(forward_batch.seq_lens_sum, sum(raw_seq_lens))

    def test_padded_replay_clears_only_selected_graph_draft_probs_rows(self):
        # max_bs=8, selected bucket bs=3, raw_bs=2: tail rows [3:8] stay untouched
        max_bs = 8
        selected_bs = 3
        raw_bs = 2
        vocab = 8
        sentinel = 9.0

        for mode in ("copied", "none"):
            with self.subTest(mode=mode):
                backend = _RecordingDraftBackend()
                runner = self._build_runner(backend, max_bs=max_bs)
                runner.capture_bs = [1, selected_bs, max_bs]
                runner.buffers.draft_probs = torch.full(
                    (max_bs, vocab), sentinel, dtype=torch.float32
                )

                forward_batch = self._build_forward_batch([10, 11], 21)
                if mode == "copied":
                    forward_batch.spec_info.draft_probs = torch.full(
                        (raw_bs, vocab), 0.25, dtype=torch.float32
                    )
                    expected_prefix = torch.full((raw_bs, vocab), 0.25)
                else:
                    forward_batch.spec_info.draft_probs = None
                    expected_prefix = torch.zeros((raw_bs, vocab))

                runner.execute(forward_batch)

                torch.testing.assert_close(
                    runner.buffers.draft_probs[:raw_bs], expected_prefix
                )
                torch.testing.assert_close(
                    runner.buffers.draft_probs[raw_bs:selected_bs],
                    torch.zeros((selected_bs - raw_bs, vocab)),
                )
                # rows past the selected graph bucket must not be written
                torch.testing.assert_close(
                    runner.buffers.draft_probs[selected_bs:],
                    torch.full((max_bs - selected_bs, vocab), sentinel),
                )

    def test_execute_leaves_graph_output_ownership_to_caller(self):
        backend = _RecordingDraftBackend()
        pooled_probs = torch.ones(CAPTURE_BS, NUM_STEPS, 8)
        graph_output = (None, None, None, pooled_probs)
        runner = self._build_runner(backend, graph_output=graph_output)
        forward_batch = self._build_forward_batch([3, 4, 5, 6], 18)

        output = runner.execute(forward_batch)

        self.assertIs(output[-1], pooled_probs)

    def test_rejection_sampling_params_are_read_from_the_slots(self):
        """The graph reads each row's temperature, top_k and int64 seed from its
        slot of the sampling table."""
        with patch.object(sp_pool, "num_watermark_fields", return_value=0):
            table = sp_pool.SamplingParamsTable(8, "cpu")
        floats = table.values.view(torch.float32)
        seeds = torch.tensor([7, 2**40 + 3], dtype=torch.int64).view(torch.int32)
        for slot, temperature, top_k, (lo, hi) in (
            (5, 0.7, 20, seeds[:2].tolist()),
            (2, 0.9, 1, seeds[2:].tolist()),
        ):
            floats[table.TEMPERATURE, slot] = temperature
            table.values[table.TOP_K, slot] = top_k
            table.values[table.SEED_LO, slot] = lo
            table.values[table.SEED_HI, slot] = hi
        runner = EAGLEDraftCudaGraphRunner.__new__(EAGLEDraftCudaGraphRunner)
        runner.model_runner = SimpleNamespace(
            sampling_params_pool=SimpleNamespace(table=table)
        )
        runner.temperatures = torch.ones((CAPTURE_BS, 1))
        runner.top_ks = torch.zeros((CAPTURE_BS,), dtype=torch.int32)
        runner.buffers = SimpleNamespace(
            sampling_seeds=torch.zeros((CAPTURE_BS,), dtype=torch.int64)
        )

        runner._read_sampling_params(torch.tensor([5, 2]))

        torch.testing.assert_close(runner.temperatures[:2, 0], torch.tensor([0.7, 0.9]))
        self.assertEqual(runner.top_ks[:2].tolist(), [20, 1])
        self.assertEqual(runner.buffers.sampling_seeds[:2].tolist(), [7, 2**40 + 3])

    def test_padded_replay_preserves_aliased_dsa_seed_topk(self):
        backend = _RecordingDraftBackend()
        runner = self._build_runner(backend)
        seed_buf = torch.full((CAPTURE_BS, 2), 99, dtype=torch.int32)
        runner.buffers.dsa_seed_topk = seed_buf
        forward_batch = self._build_forward_batch([5, 6, 7], 18)

        for base in (10, 40):
            expected = torch.tensor(
                [[base + 1, base + 2], [base + 3, base + 4], [base + 5, base + 6]],
                dtype=torch.int32,
            )
            seed_buf[:3].copy_(expected)
            forward_batch.spec_info.dsa_topk_indices = seed_buf[:3]
            runner.execute(forward_batch)
            self.assertIsNone(forward_batch.spec_info.dsa_topk_indices)
            self.assertTrue(torch.equal(seed_buf[:3], expected))
            self.assertTrue(
                torch.equal(seed_buf[3:], torch.zeros((1, 2), dtype=torch.int32))
            )

    def test_sampling_variant_no_dsa_seed_branches(self):
        seed_buf = torch.zeros((CAPTURE_BS, 3), dtype=torch.int32)
        seed_in = torch.zeros((2, 3), dtype=torch.int32)
        cases = (
            ("default_off", None, seed_buf, None, None),
            ("no_seed_buf", True, None, None, None),
            ("seed_present", True, seed_buf, seed_in, None),
            ("seedless_enabled", True, seed_buf, None, _NO_DSA_SEED_VARIANT),
        )
        with patch.object(
            draft_graph,
            "get_spec",
            return_value=SimpleNamespace(speculative_use_rejection_sampling=False),
        ):
            for name, flag, buf, seed, expected in cases:
                with self.subTest(case=name):
                    runner = self._build_runner(_RecordingDraftBackend())
                    if flag is not None:
                        runner._draft_noseed_cuda_graph = flag
                    runner.buffers.dsa_seed_topk = buf
                    fb = SimpleNamespace(
                        sampling_info=None,
                        spec_info=SimpleNamespace(dsa_topk_indices=seed),
                    )
                    self.assertEqual(runner._sampling_variant(fb), expected)

    def test_execute_selects_no_dsa_seed_graph_key_with_padding(self):
        backend = _RecordingDraftBackend()
        runner = self._build_runner(backend)
        runner._draft_noseed_cuda_graph = True
        runner.buffers.dsa_seed_topk = torch.ones(CAPTURE_BS, 3, dtype=torch.int32)

        forward_batch = self._build_forward_batch([10, 12], 22)
        forward_batch.sampling_info = SimpleNamespace(
            facts=SimpleNamespace(all_greedy=True)
        )
        forward_batch.spec_info.dsa_topk_indices = None

        with patch.object(
            draft_graph,
            "get_spec",
            return_value=SimpleNamespace(speculative_use_rejection_sampling=True),
        ):
            runner.execute(forward_batch)

        self.assertEqual(len(backend.replayed_keys), 1)
        self.assertEqual(backend.replayed_keys[0].size, CAPTURE_BS)
        self.assertEqual(
            backend.replayed_keys[0].variant_label,
            f"{_GREEDY_VARIANT}_{_NO_DSA_SEED_VARIANT}",
        )
        self.assertEqual(forward_batch.batch_size, 2)
        self.assertEqual(forward_batch.seq_lens_sum, 22)


if __name__ == "__main__":
    unittest.main()
