"""Tests for gating the prefill/decode interval on the running batch."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.managers.prefill_delayer import (
    PrefillDelayer,
    RecentPrefillBatchSizeTracker,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components import dp_attn
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel, get_schedule
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_scheduler(
    *,
    interval: int,
    min_bs: int,
    require_mlp_sync: bool = False,
    dp_max_decoding_bs=None,
    pp_loop_size: int = 1,
) -> Scheduler:
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.prefill_decode_interval = interval
    scheduler._prefill_decode_interval_remaining = 0
    scheduler.prefill_decode_interval_min_bs = min_bs
    scheduler.require_mlp_sync = require_mlp_sync
    scheduler._dp_max_decoding_bs_by_mb = (dp_max_decoding_bs,) * pp_loop_size
    scheduler._dp_max_decoding_bs_mb_id = 0
    return scheduler


def _arm(scheduler: Scheduler) -> None:
    scheduler._arm_prefill_decode_interval(
        SimpleNamespace(
            forward_mode=SimpleNamespace(is_extend=lambda: True),
            is_extend_in_batch=True,
        )
    )


def _make_running_batch(batch_size: int, *, prefill_only: bool = False):
    return SimpleNamespace(
        batch_size=lambda: batch_size,
        is_empty=lambda: batch_size == 0,
        is_prefill_only=prefill_only,
    )


class TestPrefillDecodeIntervalMinBs(unittest.TestCase):
    def test_large_running_batch_defers_prefill(self):
        scheduler = _make_scheduler(interval=2, min_bs=8)
        _arm(scheduler)

        self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(8)))
        self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(9)))
        self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(9)))

    def test_running_batch_shrinking_below_threshold_ends_interval(self):
        scheduler = _make_scheduler(interval=4, min_bs=8)
        _arm(scheduler)

        self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(8)))
        self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(5)))
        self.assertEqual(scheduler._prefill_decode_interval_remaining, 0)

    def test_prefill_only_running_batch_ends_interval_with_min_bs(self):
        scheduler = _make_scheduler(interval=4, min_bs=2)
        _arm(scheduler)

        self.assertFalse(
            scheduler._should_defer_prefill(_make_running_batch(5, prefill_only=True))
        )
        self.assertEqual(scheduler._prefill_decode_interval_remaining, 0)


class TestPrefillDecodeIntervalNothingDecodes(CustomTestCase):
    """With min_bs=0, the interval applies while any rank is decoding and skips
    once no rank is decoding (or when multi-DP metadata was not gathered)."""

    def test_dp_defers_when_peer_decodes_and_skips_when_all_idle_or_unsynced(self):
        with published_topology(tp_size=2, attn_dp_size=2):
            # Peer rank is decoding (max=2): defer despite local empty/prefill-only.
            scheduler = _make_scheduler(
                interval=2, min_bs=0, require_mlp_sync=True, dp_max_decoding_bs=2
            )
            _arm(scheduler)
            self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(0)))
            running = _make_running_batch(3, prefill_only=True)
            self.assertTrue(scheduler._should_defer_prefill(running))
            self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(0)))

            # No DP rank is decoding (max=0): skip immediately.
            scheduler = _make_scheduler(
                interval=2, min_bs=0, require_mlp_sync=True, dp_max_decoding_bs=0
            )
            _arm(scheduler)
            self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(0)))
            self.assertEqual(scheduler._prefill_decode_interval_remaining, 0)

            # Unsynced multi-DP metadata (None): never defer.
            scheduler = _make_scheduler(
                interval=2, min_bs=0, require_mlp_sync=True, dp_max_decoding_bs=None
            )
            _arm(scheduler)
            self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(4)))
            self.assertEqual(scheduler._prefill_decode_interval_remaining, 0)

    def test_single_dp_with_mlp_sync_uses_local_batch_without_lag(self):
        """With num_dp_ranks=1 and require_mlp_sync=True (require_gathered_buffer),
        deferral reads the live local running_batch rather than stale DP state."""
        with published_topology(tp_size=2, attn_dp_size=1):
            scheduler = _make_scheduler(
                interval=4, min_bs=2, require_mlp_sync=True, dp_max_decoding_bs=8
            )
            _arm(scheduler)

            self.assertTrue(scheduler._should_defer_prefill(_make_running_batch(3)))
            # Shrinking below min_bs locally ends the interval immediately,
            # ignoring the stale dp_max_decoding_bs=8.
            self.assertFalse(scheduler._should_defer_prefill(_make_running_batch(1)))
            self.assertEqual(scheduler._prefill_decode_interval_remaining, 0)


class _CpuGroup:
    """A CPU group of DP ranks, one thread per rank. A collective completes
    only when every rank enters the same one, otherwise all of them fail, as a
    mismatched gloo collective does."""

    def __init__(self, world_size: int):
        self._barrier = threading.Barrier(world_size, timeout=10)
        self._entered = [None] * world_size
        self._thread = threading.local()
        self.log = [[] for _ in range(world_size)]

    def run(self, steps):
        errors = [None] * len(steps)

        def target(rank):
            self._thread.rank = rank
            try:
                steps[rank]()
            except Exception as e:
                errors[rank] = e

        threads = [
            threading.Thread(target=target, args=(r,)) for r in range(len(steps))
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return errors

    def collective(self, name, local):
        rank = self._thread.rank
        self.log[rank].append(name)
        self._entered[rank] = (name, local)
        self._barrier.wait()
        entered = list(self._entered)
        self._barrier.wait()
        if len({n for n, _ in entered}) > 1:
            raise RuntimeError(f"collective mismatch: {[n for n, _ in entered]}")
        return [row for _, row in entered]

    def delayer_all_gather(self, output, local, group=None):
        rows = self.collective("prefill_delayer", local)
        output.view(len(rows), -1).copy_(torch.stack(rows))

    def mlp_sync_exchange(self, output, local, group=None):
        rows = self.collective("mlp_sync", local)
        output.view(len(rows), -1).copy_(torch.stack(rows))


class _FakeReq:
    def __init__(
        self,
        rid: str,
        *,
        is_prefill_only: bool = False,
        max_new_tokens: int = 16,
    ):
        self.rid = rid
        self.finished = False
        self.seqlen = 1
        self.owner_list = None
        self.pp_linker_verdict_pending = False
        self.extend_end = 0
        self.prefix_len = 0
        self.is_prefill_only = is_prefill_only
        self.sampling_params = SimpleNamespace(max_new_tokens=max_new_tokens)


def _make_req(
    rid: str,
    *,
    is_prefill_only: bool = False,
    max_new_tokens: int = 16,
) -> _FakeReq:
    return _FakeReq(rid, is_prefill_only=is_prefill_only, max_new_tokens=max_new_tokens)


class _Batch:
    def __init__(
        self,
        reqs,
        *,
        forward_mode: ForwardMode,
        chunked_req=None,
        is_prefill_only: bool = False,
        decoding_reqs=None,
    ):
        self.reqs = list(reqs)
        self.forward_mode = forward_mode
        self.is_extend_in_batch = forward_mode.is_extend()
        self.is_prefill_only = is_prefill_only
        self.batch_is_full = False
        self.chunked_req = chunked_req
        self.decoding_reqs = decoding_reqs
        self.spec_info = None
        self.seq_lens_cpu = None
        self.dp_balance_stats = None
        self.extend_num_tokens = len(self.reqs)
        self.encoder_swa_reset = None
        self.extend_logprob_start_lens = [0] * len(self.reqs)
        self.extend_lens = [1] * len(self.reqs)
        self.prefix_lens = [0] * len(self.reqs)
        self.return_logprob = False

    def batch_size(self):
        return len(self.reqs)

    def is_empty(self):
        return not self.reqs

    def filter_batch(self, reqs_to_exclude=()):
        excluded = set(reqs_to_exclude)
        self.reqs = [r for r in self.reqs if not r.finished and r not in excluded]

    def merge_batch(self, other):
        self.reqs = self.reqs + other.reqs
        self.is_prefill_only = self.is_prefill_only and other.is_prefill_only


def _decoding_batch(num_reqs: int, *, prefix: str = "d") -> _Batch:
    return _Batch(
        [_make_req(f"{prefix}-{i}") for i in range(num_reqs)],
        forward_mode=ForwardMode.DECODE,
    )


def _extend_batch(
    num_reqs: int,
    *,
    prefix: str = "p",
    chunked_req=None,
    is_prefill_only: bool = False,
) -> _Batch:
    reqs = [_make_req(f"{prefix}-{i}") for i in range(num_reqs)]
    if chunked_req is not None:
        reqs.append(chunked_req)
    return _Batch(
        reqs,
        forward_mode=ForwardMode.EXTEND,
        chunked_req=chunked_req,
        is_prefill_only=is_prefill_only,
    )


def _make_dp_rank(
    *,
    interval: int = 2,
    min_bs: int,
    delayer=None,
    waiting: int = 0,
    spec_algorithm: SpeculativeAlgorithm = SpeculativeAlgorithm.NONE,
    prefill_batches=None,
    pp_loop_size: int = 1,
) -> Scheduler:
    """A DP-attention rank wired to a real SchedulerDPAttnAdapter."""
    s = _make_scheduler(
        interval=interval,
        min_bs=min_bs,
        require_mlp_sync=True,
        pp_loop_size=pp_loop_size,
    )
    s.scheduler_stage_metrics = None
    s.process_pending_chunked_abort = Mock()
    s._process_hicache_events = Mock()
    s.enable_fpm = False
    s.dllm_config = None
    s.chunked_reqs = IndexedReqList(ListKind.CHUNKED)
    s.running_reqs = KeyedReqList(ListKind.DECODING)
    s.enable_hisparse = False
    s.invariant_checker = Mock()
    s.spec_algorithm = spec_algorithm
    s.prefill_delayer = delayer
    s.pool_stats_observer = SimpleNamespace(
        get_pool_stats=lambda: SimpleNamespace(get_max_pool_usage=lambda: 0.5)
    )
    s.prefill_bs_tracker = RecentPrefillBatchSizeTracker()
    s.max_prefill_bs = 0
    s.max_running_requests = 8
    s.admitted = []
    pending_batches = list(prefill_batches or ())

    def plan_prefill(prefill_delayer_single_pass, running_batch):
        planned = pending_batches.pop(0) if pending_batches else None
        if planned is not None:
            if (
                planned.chunked_req is not None
                and planned.chunked_req not in s.chunked_reqs
            ):
                move([planned.chunked_req], s.chunked_reqs)
            if prefill_delayer_single_pass is not None:
                prefill_delayer_single_pass.negotiate_should_allow_prefill(
                    local_prefillable=True,
                    running_batch=running_batch.batch_size(),
                    max_prefill_bs=s.max_prefill_bs,
                    max_running_requests=s.max_running_requests,
                    waiting_queue_len=max(waiting, 1),
                )
            return planned, running_batch
        if not waiting:
            return None, running_batch
        if prefill_delayer_single_pass is None or (
            prefill_delayer_single_pass.negotiate_should_allow_prefill(
                local_prefillable=True,
                running_batch=running_batch.batch_size(),
                max_prefill_bs=s.max_prefill_bs,
                max_running_requests=s.max_running_requests,
                waiting_queue_len=waiting,
            )
        ):
            s.admitted.append(waiting)
        return None, running_batch

    def run_decode(batch):
        batch.forward_mode = ForwardMode.DECODE
        return batch

    s._get_new_batch_prefill_raw = Mock(side_effect=plan_prefill)
    s.update_running_batch = run_decode
    s.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(
            prefill_cuda_graph_runner=None,
            spec_algorithm=spec_algorithm,
            model_config=object(),
        )
    )
    s.req_to_token_pool = None
    s.token_to_kv_pool_allocator = None
    s.tree_cache = None
    s.model_config = object()
    s.weight_updater = SimpleNamespace(offload_tags=set())
    s.gracefully_exit = False
    s.handle_peer_shutdown = Mock()
    s.gc_controller = SimpleNamespace(full_gc_vote_callbacks=lambda: {})
    s.rust_server = None
    s.init_dp_attn_adapter()
    s.ngram_embedding_manager = Mock()
    s.ngram_embedding_manager.prepare_for_forward.side_effect = lambda b, **_: b
    return s


class TestPrefillDecodeIntervalDpMinBs(CustomTestCase):
    """Under DP attention, --prefill-decode-interval-min-bs must be evaluated
    against the DP-wide max decoding batch size gathered through MLP sync so
    a lightly-loaded rank cannot bypass the interval and stall decoding peers."""

    def setUp(self):
        super().setUp()
        self.enterContext(published_topology(tp_size=2, attn_dp_size=2))
        self.enterContext(
            get_parallel().override(
                tp_group=SimpleNamespace(
                    cpu_group=object(),
                    device_group=object(),
                    device="cpu",
                    active_ranks_cpu=torch.ones(2, dtype=torch.int64),
                )
            )
        )
        self.enterContext(get_schedule().override(disable_overlap_schedule=False))
        self.group = _CpuGroup(world_size=2)
        tbo_preparer = SimpleNamespace(
            prepare_all_gather=lambda batch: (
                False,
                batch.forward_mode.value
                if batch is not None
                else ForwardMode.IDLE.value,
            ),
            compute_output=lambda _: (None, ForwardMode.DECODE),
        )
        self.enterContext(
            patch(
                "sglang.srt.managers.prefill_delayer.all_gather_single",
                side_effect=self.group.delayer_all_gather,
            )
        )
        self.enterContext(
            patch.object(
                dp_attn,
                "exchange_sync_rows",
                side_effect=self.group.mlp_sync_exchange,
            )
        )
        self.enterContext(
            patch.object(dp_attn, "TboDPAttentionPreparer", return_value=tbo_preparer)
        )
        self.enterContext(
            patch.object(dp_attn, "world_dp_gather_enabled", return_value=False)
        )
        self.enterContext(
            patch.object(dp_attn, "check_cuda_graph_backend", return_value=False)
        )
        self.enterContext(
            patch.object(dp_attn, "cuda_graph_fully_disabled", return_value=True)
        )
        self.enterContext(
            patch.object(dp_attn, "require_mlp_tp_gather", return_value=True)
        )
        self.enterContext(
            patch.object(
                dp_attn.SchedulerDPAttnAdapter,
                "get_idle_batch",
                side_effect=lambda: _Batch([], forward_mode=ForwardMode.IDLE),
            )
        )

    def _delayer(self):
        return PrefillDelayer(max_delay_passes=30, token_usage_low_watermark=None)

    def _step(self, ranks, running_batches, last_batches):
        plans = [None] * len(ranks)

        def run_rank(idx):
            plans[idx] = ranks[idx].get_next_batch_to_run(
                running_batches[idx], last_batches[idx]
            )

        errors = self.group.run([lambda i=i: run_rank(i) for i in range(len(ranks))])
        self.assertEqual(errors, [None] * len(ranks))
        return plans

    def test_rank_below_min_bs_defers_while_peer_meets_min_bs(self):
        """A DP rank below min_bs must still defer when a peer meets min_bs,
        and neither rank should enter the prefill delayer collective."""
        for label, delayer_fn in (
            ("no_delayer", lambda: None),
            ("delayer", self._delayer),
        ):
            with self.subTest(label):
                self.group.log = [[], []]
                chunked = _make_req("chunk-r1")
                delayers = [delayer_fn(), delayer_fn()]
                ranks = [
                    _make_dp_rank(min_bs=2, delayer=delayers[0]),
                    _make_dp_rank(
                        min_bs=2,
                        delayer=delayers[1],
                        waiting=1,
                        prefill_batches=[_extend_batch(0, chunked_req=chunked)],
                    ),
                ]
                running = [
                    _decoding_batch(3, prefix="r0"),
                    _decoding_batch(1, prefix="r1"),
                ]

                # Round 0: rank 1 runs a chunked prefill while rank 0 has 3 decoding reqs.
                plans = self._step(ranks, running, [None, None])
                for s in ranks:
                    s._get_new_batch_prefill_raw.reset_mock()
                self.group.log = [[], []]

                # Round 1: rank 1 still has only 1 decoding req (< min_bs=2),
                # but rank 0 has 3 (>= 2), so both ranks must defer together.
                self._step(
                    ranks,
                    [p.running_batch for p in plans],
                    [p.batch_to_run for p in plans],
                )
                for s in ranks:
                    s._get_new_batch_prefill_raw.assert_not_called()
                    self.assertEqual(s._prefill_decode_interval_remaining, 1)
                self.assertEqual(self.group.log, [["mlp_sync"], ["mlp_sync"]])
                if delayers[0] is not None:
                    # Round 0 delayed once ("mixed"); round 1 skipped delayer
                    # on both ranks so delayed_count stays symmetric at 1.
                    self.assertEqual(
                        [d._curr_state.delayed_count for d in delayers], [1, 1]
                    )

    def test_all_ranks_below_min_bs_admit_prefill_and_enter_delayer_together(self):
        """When every DP rank is below min_bs, all ranks clear the interval,
        enter the prefill delayer together, and keep symmetric delayer state."""
        chunked = _make_req("chunk-r1")
        delayers = [self._delayer(), self._delayer()]
        ranks = [
            _make_dp_rank(min_bs=2, delayer=delayers[0], waiting=0),
            _make_dp_rank(
                min_bs=2,
                delayer=delayers[1],
                waiting=1,
                prefill_batches=[_extend_batch(0, chunked_req=chunked)],
            ),
        ]
        running = [_decoding_batch(1, prefix="r0"), _decoding_batch(1, prefix="r1")]

        plans = self._step(ranks, running, [None, None])
        for s in ranks:
            s._get_new_batch_prefill_raw.reset_mock()
        self.group.log = [[], []]

        self._step(
            ranks,
            [p.running_batch for p in plans],
            [p.batch_to_run for p in plans],
        )
        for s in ranks:
            s._get_new_batch_prefill_raw.assert_called_once()
            self.assertEqual(s._prefill_decode_interval_remaining, 0)
        self.assertEqual(
            self.group.log,
            [["prefill_delayer", "mlp_sync"], ["prefill_delayer", "mlp_sync"]],
        )
        # Round 0 and round 1 were both "mixed" (only rank 1 prefillable), so
        # both delayers held round 1 and advanced delayed_count identically.
        self.assertEqual(ranks[1].admitted, [])
        self.assertEqual([d._curr_state.delayed_count for d in delayers], [2, 2])

    def test_interval_ends_once_busiest_peer_drops_below_min_bs(self):
        """When the busiest DP rank shrinks below min_bs on a decode step, the
        following step clears the interval and admits prefill on all ranks."""
        chunked = _make_req("chunk-r1")
        ranks = [
            _make_dp_rank(interval=4, min_bs=2),
            _make_dp_rank(
                interval=4,
                min_bs=2,
                prefill_batches=[_extend_batch(0, chunked_req=chunked)],
            ),
        ]
        running = [_decoding_batch(3, prefix="r0"), _decoding_batch(1, prefix="r1")]

        # Round 0: extend arms interval=4 with DP max decoding bs = 3.
        plans = self._step(ranks, running, [None, None])
        # Two requests finish on rank 0 before round 1.
        for req in plans[0].running_batch.reqs[:2]:
            req.finished = True
        for s in ranks:
            s._get_new_batch_prefill_raw.reset_mock()

        # Round 1: defers using round 0's synced count (3), then decodes [1, 1].
        plans = self._step(
            ranks,
            [p.running_batch for p in plans],
            [p.batch_to_run for p in plans],
        )
        for s in ranks:
            s._get_new_batch_prefill_raw.assert_not_called()

        # Round 2: both ranks see DP max = 1 < 2 and clear the interval.
        self._step(
            ranks,
            [p.running_batch for p in plans],
            [p.batch_to_run for p in plans],
        )
        for s in ranks:
            s._get_new_batch_prefill_raw.assert_called_once()
            self.assertEqual(s._prefill_decode_interval_remaining, 0)

    def test_prefill_post_step_count_distinguishes_completed_and_chunked_prefills(self):
        """An unfinished chunked prefill on an idle cluster must not hold back
        the next chunk, whereas completed prefills that fill >= min_bs must."""
        # Chunked prefill from empty: projected decoding count stays 0.
        chunked = _make_req("chunk-only")
        ranks = [
            _make_dp_rank(
                min_bs=0,
                prefill_batches=[_extend_batch(0, chunked_req=chunked)],
            ),
            _make_dp_rank(min_bs=0),
        ]
        plans = self._step(
            ranks, [_decoding_batch(0), _decoding_batch(0)], [None, None]
        )
        for s in ranks:
            s._get_new_batch_prefill_raw.reset_mock()
        self._step(
            ranks,
            [p.running_batch for p in plans],
            [p.batch_to_run for p in plans],
        )
        for s in ranks:
            s._get_new_batch_prefill_raw.assert_called_once()
            self.assertEqual(s._prefill_decode_interval_remaining, 0)

        # Non-chunked prefill of 3 requests from empty: projected decoding count
        # is 3 (>= min_bs=2), so the next round must defer on both ranks.
        ranks = [
            _make_dp_rank(min_bs=2, prefill_batches=[_extend_batch(3, prefix="new")]),
            _make_dp_rank(min_bs=2),
        ]
        plans = self._step(
            ranks, [_decoding_batch(0), _decoding_batch(0)], [None, None]
        )
        for s in ranks:
            s._get_new_batch_prefill_raw.reset_mock()
        self._step(
            ranks,
            [p.running_batch for p in plans],
            [p.batch_to_run for p in plans],
        )
        for s in ranks:
            s._get_new_batch_prefill_raw.assert_not_called()
            self.assertEqual(s._prefill_decode_interval_remaining, 1)

    def test_spec_decode_prefill_step_syncs_peer_running_batch(self):
        """With speculative decoding, a prefill step finishes at the first
        MLP-sync gather (peers become IDLE); that gather must still report the
        peers' paused running_batch size so the next step defers."""
        chunked = _make_req("chunk-spec")
        ranks = [
            _make_dp_rank(min_bs=2, spec_algorithm=SpeculativeAlgorithm.EAGLE),
            _make_dp_rank(
                min_bs=2,
                spec_algorithm=SpeculativeAlgorithm.EAGLE,
                prefill_batches=[_extend_batch(0, chunked_req=chunked)],
            ),
        ]
        running = [_decoding_batch(3, prefix="r0"), _decoding_batch(1, prefix="r1")]

        plans = self._step(ranks, running, [None, None])
        # Rank 0 became IDLE at the first gather while holding 3 decoding reqs.
        self.assertEqual(plans[0].batch_to_run.forward_mode, ForwardMode.IDLE)
        for s in ranks:
            s._get_new_batch_prefill_raw.reset_mock()

        self._step(
            ranks,
            [p.running_batch for p in plans],
            [p.batch_to_run for p in plans],
        )
        for s in ranks:
            s._get_new_batch_prefill_raw.assert_not_called()
            self.assertEqual(s._prefill_decode_interval_remaining, 1)

    def test_spec_decode_coordination_single_gather_syncs_peer_running_batch(self):
        """With SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=1, only the single
        post-decode gather runs and must still propagate peer decoding counts."""
        chunked = _make_req("chunk-coord")
        ranks = [
            _make_dp_rank(min_bs=2, spec_algorithm=SpeculativeAlgorithm.EAGLE),
            _make_dp_rank(
                min_bs=2,
                spec_algorithm=SpeculativeAlgorithm.EAGLE,
                prefill_batches=[_extend_batch(0, chunked_req=chunked)],
            ),
        ]
        running = [_decoding_batch(3, prefix="r0"), _decoding_batch(1, prefix="r1")]

        with envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.override(True):
            plans = self._step(ranks, running, [None, None])
            self.assertEqual(self.group.log, [["mlp_sync"], ["mlp_sync"]])
            for s in ranks:
                s._get_new_batch_prefill_raw.reset_mock()

            self._step(
                ranks,
                [p.running_batch for p in plans],
                [p.batch_to_run for p in plans],
            )
            for s in ranks:
                s._get_new_batch_prefill_raw.assert_not_called()
                self.assertEqual(s._prefill_decode_interval_remaining, 1)

    def test_mixed_chunk_and_single_token_prefills_count_decoders_accurately(self):
        """Mixed-chunk batches must not double-count decoding_reqs and must
        exclude per-request is_prefill_only and max_new_tokens<=1 prefills."""
        decode_req = _make_req("dec-0")
        prefill_only_req = _make_req("po-0", is_prefill_only=True, max_new_tokens=0)
        one_tok_req = _make_req("one-0", max_new_tokens=1)
        spec_zero_tok_req = _make_req(
            "spec-zero-0", is_prefill_only=False, max_new_tokens=0
        )
        # Simulates mix_with_running: running_batch is emptied and decoding_reqs
        # are folded into the MIXED batch alongside non-decoding prefills.
        mixed_batch = _Batch(
            [decode_req, prefill_only_req, one_tok_req, spec_zero_tok_req],
            forward_mode=ForwardMode.MIXED,
            decoding_reqs=[decode_req],
            is_prefill_only=False,
        )
        ranks = [
            _make_dp_rank(min_bs=2, prefill_batches=[mixed_batch]),
            _make_dp_rank(min_bs=2),
        ]

        # Only decode_req (count=1 < min_bs=2) will decode next step; none of
        # the 3 non-decoding prefills may inflate the count to >= 2.
        plans = self._step(
            ranks, [_decoding_batch(0), _decoding_batch(0)], [None, None]
        )
        self.assertEqual(ranks[0]._dp_max_decoding_bs_by_mb[0], 1)
        self.assertEqual(ranks[1]._dp_max_decoding_bs_by_mb[0], 1)
        for s in ranks:
            s._get_new_batch_prefill_raw.reset_mock()

        self._step(
            ranks,
            [p.running_batch for p in plans],
            [p.batch_to_run for p in plans],
        )
        for s in ranks:
            s._get_new_batch_prefill_raw.assert_called_once()
            self.assertEqual(s._prefill_decode_interval_remaining, 0)

    def test_skip_all_gather_disables_deferral_without_delayer_hang(self):
        """With SGLANG_SCHEDULER_SKIP_ALL_GATHER=1 (e.g. DWDP), metadata is not
        gathered across DP ranks; neither rank defers so both enter
        PrefillDelayer symmetrically instead of deadlocking."""
        delayers = [self._delayer(), self._delayer()]
        ranks = [
            _make_dp_rank(
                min_bs=2,
                delayer=delayers[0],
                waiting=1,
                prefill_batches=[_extend_batch(1, prefix="p0")],
            ),
            _make_dp_rank(
                min_bs=2,
                delayer=delayers[1],
                waiting=1,
                prefill_batches=[_extend_batch(1, prefix="p1")],
            ),
        ]
        running = [_decoding_batch(3, prefix="r0"), _decoding_batch(1, prefix="r1")]

        with envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.override(True):
            plans = self._step(ranks, running, [None, None])
            self.assertIsNone(ranks[0]._dp_max_decoding_bs_by_mb[0])
            self.assertIsNone(ranks[1]._dp_max_decoding_bs_by_mb[0])
            for s in ranks:
                s._get_new_batch_prefill_raw.reset_mock()
            self.group.log = [[], []]

            self._step(
                ranks,
                [p.running_batch for p in plans],
                [p.batch_to_run for p in plans],
            )
            for s in ranks:
                s._get_new_batch_prefill_raw.assert_called_once()
                self.assertEqual(s._prefill_decode_interval_remaining, 0)
            self.assertEqual(self.group.log, [["prefill_delayer"], ["prefill_delayer"]])

    def test_pp_microbatches_isolate_dp_max_decoding_bs(self):
        """Under PP>1, microbatch 1's gather must not overwrite microbatch 0's
        synced DP max decoding batch size."""
        chunked_mb0 = _make_req("chunk-mb0")
        ranks = [
            _make_dp_rank(interval=4, min_bs=6, pp_loop_size=2),
            _make_dp_rank(
                interval=4,
                min_bs=6,
                pp_loop_size=2,
                prefill_batches=[_extend_batch(0, chunked_req=chunked_mb0)],
            ),
        ]
        mb0_running = [
            _decoding_batch(10, prefix="mb0-r0"),
            _decoding_batch(2, prefix="mb0-r1"),
        ]
        mb1_running = [
            _decoding_batch(0, prefix="mb1-r0"),
            _decoding_batch(0, prefix="mb1-r1"),
        ]

        # Iteration 1, mb0: rank 1 extends while rank 0 has 10 decoders -> mb0 max = 10.
        for s in ranks:
            s._dp_max_decoding_bs_mb_id = 0
        mb0_plans = self._step(ranks, mb0_running, [None, None])

        # Iteration 1, mb1: empty on both ranks; must not read mb0's 10 or clobber it.
        for s in ranks:
            s._dp_max_decoding_bs_mb_id = 1
            s._get_new_batch_prefill_raw.reset_mock()
        mb1_plans = self._step(ranks, mb1_running, [None, None])
        for s in ranks:
            s._get_new_batch_prefill_raw.assert_called_once()
            self.assertEqual(s._dp_max_decoding_bs_by_mb, (10, 0))

        # Re-arm interval as if a prefill ran; mb0 still sees its own max=10 and defers.
        for s in ranks:
            _arm(s)
            s._dp_max_decoding_bs_mb_id = 0
            s._get_new_batch_prefill_raw.reset_mock()
        self._step(
            ranks,
            [p.running_batch for p in mb0_plans],
            [p.batch_to_run for p in mb0_plans],
        )
        for s in ranks:
            s._get_new_batch_prefill_raw.assert_not_called()
            self.assertEqual(s._prefill_decode_interval_remaining, 3)

        # mb1 sees its own max=0 (< 6) and admits instead of inheriting mb0's 10.
        for s in ranks:
            s._dp_max_decoding_bs_mb_id = 1
            s._get_new_batch_prefill_raw.reset_mock()
        self._step(
            ranks,
            [p.running_batch for p in mb1_plans],
            [p.batch_to_run for p in mb1_plans],
        )
        for s in ranks:
            s._get_new_batch_prefill_raw.assert_called_once()
            self.assertEqual(s._prefill_decode_interval_remaining, 0)

    def test_min_bs_zero_ranks_defer_together_without_delayer_gather(self):
        chunked = _make_req("chunk-r1")
        ranks = [
            _make_dp_rank(min_bs=0, delayer=self._delayer()),
            _make_dp_rank(
                min_bs=0,
                delayer=self._delayer(),
                prefill_batches=[_extend_batch(0, chunked_req=chunked)],
            ),
        ]
        running = [_decoding_batch(3, prefix="r0"), _decoding_batch(1, prefix="r1")]

        plans = self._step(ranks, running, [None, None])
        for s in ranks:
            s._get_new_batch_prefill_raw.reset_mock()
        self.group.log = [[], []]

        self._step(
            ranks,
            [p.running_batch for p in plans],
            [p.batch_to_run for p in plans],
        )
        for s in ranks:
            s._get_new_batch_prefill_raw.assert_not_called()
        self.assertEqual(self.group.log, [["mlp_sync"], ["mlp_sync"]])


if __name__ == "__main__":
    unittest.main()
