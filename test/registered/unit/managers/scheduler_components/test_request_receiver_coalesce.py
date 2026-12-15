"""Unit tests for scheduler-gated idle ingress coalescing in request_receiver.py."""

import unittest
from array import array
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import torch.distributed  # noqa: E402
import zmq  # noqa: E402

from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    AbortReq,
    BatchTokenizedGenerateReqInput,
    FlushCacheReqInput,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    sock_send,
)
from sglang.srt.managers.req import Req  # noqa: E402
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.scheduler_components.request_list import move  # noqa: E402
from sglang.srt.managers.scheduler_components.request_receiver import (  # noqa: E402
    SchedulerRequestReceiver,
    resolve_idle_coalesce_target_bs,
)
from sglang.srt.runtime_context import get_context  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from sglang.srt.server_args import prepare_server_args  # noqa: E402
from sglang.test.scheduler_test_utils import empty_request_lists  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_gen_req(rid: str) -> TokenizedGenerateReqInput:
    return TokenizedGenerateReqInput(
        rid=rid,
        input_text="hello",
        input_ids=array("q", [1, 2, 3]),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=8),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=True,
        http_worker_ipc="ipc://worker",
    )


def _make_embed_req(rid: str) -> TokenizedEmbeddingReqInput:
    return TokenizedEmbeddingReqInput(
        rid=rid,
        input_text="embed",
        input_ids=array("q", [1, 2]),
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=1),
        http_worker_ipc="ipc://worker",
    )


class _FakeZmqPullSocket:
    """Deterministic fake ZMQ socket feeding staged batches per poll call."""

    def __init__(self, initial_items, poll_batches=(), on_poll=None):
        self._ready = deque(initial_items)
        self._poll_batches = deque(poll_batches)
        self._on_poll = on_poll
        self.poll_calls = []

    def recv(self, flags=0):
        if self._ready:
            return self._ready.popleft()
        raise zmq.Again()

    def poll(self, timeout=None, flags=zmq.POLLIN):
        self.poll_calls.append((timeout, flags))
        if self._on_poll is not None:
            self._on_poll(timeout)
        if self._poll_batches:
            nxt = self._poll_batches.popleft()
            if nxt:
                self._ready.extend(nxt)
                return zmq.POLLIN
        return 0

    @property
    def remaining_count(self) -> int:
        return len(self._ready) + sum(len(b) for b in self._poll_batches)


def _parallel_single_rank(tp_rank: int = 0, tp_size: int = 1, tp_group=None):
    return SimpleNamespace(
        pp_rank=0,
        pp_size=1,
        attn_tp_rank=tp_rank,
        attn_tp_size=tp_size,
        attn_cp_rank=0,
        attn_cp_size=1,
        attn_dp_rank=0,
        attn_dp_size=1,
        attn_dp_enabled=False,
        tp_size=tp_size,
        tp_rank=tp_rank,
        tp_group=tp_group,
    )


def _make_receiver(
    sock,
    *,
    idle_coalesce_ms: float = 20.0,
    idle_coalesce_target_bs: int = 4,
    can_coalesce_idle=lambda: True,
    max_recv_per_poll: int = -1,
) -> SchedulerRequestReceiver:
    return SchedulerRequestReceiver(
        recv_from_tokenizer=sock,
        recv_skipper=None,
        input_blocker=None,
        mm_receiver=None,
        model_config=SimpleNamespace(is_multimodal=False),
        max_recv_per_poll=max_recv_per_poll,
        request_retirer=MagicMock(),
        get_last_batch=lambda: None,
        rust_server_mode=False,
        idle_coalesce_ms=idle_coalesce_ms,
        idle_coalesce_target_bs=idle_coalesce_target_bs,
        can_coalesce_idle=can_coalesce_idle,
    )


def _tp2_coalesce_worker(rank: int, init_file: str) -> None:
    torch.distributed.init_process_group(
        backend="gloo", init_method=Path(init_file).as_uri(), rank=rank, world_size=2
    )
    ctx = zmq.Context()
    push_sock = None
    pull_sock = None
    try:
        tp_group = SimpleNamespace(
            rank=rank,
            ranks=[0, 1],
            cpu_group=torch.distributed.group.WORLD,
        )
        par = _parallel_single_rank(tp_rank=rank, tp_size=2, tp_group=tp_group)
        if rank == 0:
            pull_sock = ctx.socket(zmq.PULL)
            port = pull_sock.bind_to_random_port("tcp://127.0.0.1")
            push_sock = ctx.socket(zmq.PUSH)
            push_sock.connect(f"tcp://127.0.0.1:{port}")
            for i in range(4):
                sock_send(push_sock, _make_gen_req(f"tp-req-{i}"))
        else:
            pull_sock = MagicMock()

        receiver = _make_receiver(
            pull_sock,
            idle_coalesce_ms=50.0,
            idle_coalesce_target_bs=4,
            can_coalesce_idle=lambda: True,
        )
        with (
            patch(
                "sglang.srt.managers.scheduler_components.request_receiver.get_parallel",
                return_value=par,
            ),
            patch(
                "sglang.srt.managers.scheduler_components.request_receiver.get_disagg",
                return_value=SimpleNamespace(
                    language_only=False, encoder_transfer_backend=None
                ),
            ),
            envs.SGLANG_OPT_SCHEDULER_SHM_SYNC.override(False),
        ):
            got = receiver.recv_requests()
            assert [r.rid for r in got] == [f"tp-req-{i}" for i in range(4)], got
            assert all(r.filler_seed is not None for r in got)
            # Verify rank 0 and rank 1 received identical filler seeds via broadcast
            seed_tensor = torch.tensor([got[0].filler_seed], dtype=torch.int64)
            gathered = [torch.zeros(1, dtype=torch.int64) for _ in range(2)]
            torch.distributed.all_gather(
                gathered, seed_tensor, group=torch.distributed.group.WORLD
            )
            assert int(gathered[0].item()) == int(gathered[1].item())
    finally:
        if push_sock is not None:
            push_sock.close(0)
        if pull_sock is not None and hasattr(pull_sock, "close"):
            pull_sock.close(0)
        ctx.term()
        torch.distributed.destroy_process_group()


class TestRequestReceiverIdleCoalesce(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            patch(
                "sglang.srt.managers.scheduler_components.request_receiver.get_parallel",
                return_value=_parallel_single_rank(),
            )
        )
        self.enterContext(
            patch(
                "sglang.srt.managers.scheduler_components.request_receiver.get_disagg",
                return_value=SimpleNamespace(
                    language_only=False, encoder_transfer_backend=None
                ),
            )
        )
        self.enterContext(
            patch(
                "sglang.srt.managers.scheduler_components.request_receiver.sock_recv",
                side_effect=lambda s, flags: s.recv(flags),
            )
        )

    def test_resolve_target_bs(self):
        self.assertEqual(resolve_idle_coalesce_target_bs(None, 8), 8)
        self.assertEqual(resolve_idle_coalesce_target_bs(4, 8), 4)
        self.assertEqual(resolve_idle_coalesce_target_bs(16, 8), 8)
        self.assertEqual(resolve_idle_coalesce_target_bs(None, None), 0)
        self.assertEqual(resolve_idle_coalesce_target_bs(0, 8), 8)

    def test_default_disabled_never_polls_or_queries_idle(self):
        idle_cb = MagicMock(return_value=True)
        sock = _FakeZmqPullSocket([_make_gen_req("r0")], [[_make_gen_req("r1")]])
        receiver = _make_receiver(
            sock,
            idle_coalesce_ms=0.0,
            idle_coalesce_target_bs=4,
            can_coalesce_idle=idle_cb,
        )
        got = receiver.recv_requests()
        self.assertEqual([r.rid for r in got], ["r0"])
        self.assertEqual(sock.poll_calls, [])
        idle_cb.assert_not_called()

    def test_coalesces_up_to_target_without_over_draining(self):
        # 1 initial + 5 arriving on first poll => stops at target_bs=4, leaving 2 queued.
        sock = _FakeZmqPullSocket(
            [_make_gen_req("r0")],
            [[_make_gen_req(f"r{i}") for i in range(1, 6)]],
        )
        receiver = _make_receiver(
            sock, idle_coalesce_ms=20.0, idle_coalesce_target_bs=4
        )
        got = receiver.recv_requests()
        self.assertEqual([r.rid for r in got], ["r0", "r1", "r2", "r3"])
        self.assertEqual(sock.remaining_count, 2)

    def test_respects_max_recv_per_poll(self):
        sock = _FakeZmqPullSocket(
            [_make_gen_req("r0")],
            [[_make_gen_req("r1"), _make_gen_req("r2"), _make_gen_req("r3")]],
        )
        receiver = _make_receiver(
            sock,
            idle_coalesce_ms=20.0,
            idle_coalesce_target_bs=8,
            max_recv_per_poll=3,
        )
        got = receiver.recv_requests()
        self.assertEqual([r.rid for r in got], ["r0", "r1", "r2"])
        self.assertEqual(sock.remaining_count, 1)

    def test_enforces_strict_deadline_during_continuous_arrivals(self):
        now_ns = [1_000_000_000]

        class _TrickleSocket(_FakeZmqPullSocket):
            def recv(self, flags=0):
                item = super().recv(flags)
                # Advance clock by 6 ms per inner-loop packet so packet #3 hits 10ms deadline.
                now_ns[0] += 6_000_000
                return item

        sock = _TrickleSocket(
            [_make_gen_req("r0")],
            [[_make_gen_req("r1"), _make_gen_req("r2"), _make_gen_req("r3")]],
            on_poll=lambda _timeout: None,
        )
        receiver = _make_receiver(
            sock, idle_coalesce_ms=10.0, idle_coalesce_target_bs=8
        )
        with patch(
            "sglang.srt.managers.scheduler_components.request_receiver.time.monotonic_ns",
            side_effect=lambda: now_ns[0],
        ):
            got = receiver.recv_requests()
        # r0 consumed 6ms before deadline_ns was computed; r1 (+6ms) + r2 (+6ms >= 10ms) breaks before r3!
        self.assertEqual([r.rid for r in got], ["r0", "r1", "r2"])
        self.assertEqual(sock.remaining_count, 1)

    def test_stops_immediately_on_control_or_health_messages(self):
        cases = [
            ("abort_initial", [AbortReq(rid="r0"), _make_gen_req("r1")], [], 0),
            (
                "flush_mid_window",
                [_make_gen_req("r0")],
                [[FlushCacheReqInput(), _make_gen_req("r1")]],
                1,
            ),
            (
                "health_initial",
                [_make_gen_req(f"{HEALTH_CHECK_RID_PREFIX}_1")],
                [[_make_gen_req("r1")]],
                0,
            ),
            (
                "health_in_batch_mid_window",
                [_make_gen_req("r0")],
                [
                    [
                        BatchTokenizedGenerateReqInput(
                            batch=[_make_gen_req(f"{HEALTH_CHECK_RID_PREFIX}_2")]
                        ),
                        _make_gen_req("r2"),
                    ]
                ],
                1,
            ),
            (
                "embedding_initial",
                [_make_embed_req("emb0")],
                [[_make_gen_req("r1")]],
                0,
            ),
        ]
        for name, initial, staged, expected_polls in cases:
            with self.subTest(case=name):
                sock = _FakeZmqPullSocket(initial, staged)
                receiver = _make_receiver(
                    sock, idle_coalesce_ms=20.0, idle_coalesce_target_bs=8
                )
                got = receiver.recv_requests()
                self.assertEqual(len(sock.poll_calls), expected_polls)
                if name == "flush_mid_window":
                    self.assertEqual(len(got), 2)
                    self.assertIsInstance(got[1], FlushCacheReqInput)
                    self.assertEqual(sock.remaining_count, 1)
                elif name == "health_in_batch_mid_window":
                    self.assertEqual(len(got), 2)
                    self.assertEqual(sock.remaining_count, 1)

    def test_scheduler_idle_predicate_rejects_all_busy_states(self):
        self.enterContext(
            get_context().override_server_args(disable_overlap_schedule=False)
        )

        def _build_sched():
            s = Scheduler.__new__(Scheduler)
            empty_request_lists(s)
            s.running_batch = SimpleNamespace(is_empty=lambda: True)
            s.last_batch = None
            s.result_queue = deque()
            s._pp_microbatches_drained = lambda: True
            s.pause_state = SimpleNamespace(paused=False)
            s.request_receiver = SimpleNamespace(has_pending=lambda: False)
            return s

        s = _build_sched()
        self.assertTrue(s._can_coalesce_idle_ingress())

        # Idle empty batch in overlap result_queue still counts as idle
        s.result_queue.append((SimpleNamespace(is_empty=lambda: True), None))
        self.assertTrue(s._can_coalesce_idle_ingress())

        # Non-empty unconsumed overlap result blocks coalescing
        s.result_queue.append((SimpleNamespace(is_empty=lambda: False), None))
        self.assertFalse(s._can_coalesce_idle_ingress())
        s.result_queue.clear()

        # Waiting queue non-empty blocks coalescing
        dummy_req = Req("q0", "", array("q", [1]), SamplingParams())
        move([dummy_req], s.waiting_queue)
        self.assertFalse(s._can_coalesce_idle_ingress())
        empty_request_lists(s)

        # Active chunked_req blocks coalescing
        chunk_req = Req("c0", "", array("q", [1]), SamplingParams())
        move([chunk_req], s.chunked_reqs)
        self.assertFalse(s._can_coalesce_idle_ingress())
        empty_request_lists(s)

        # Running batch non-empty blocks coalescing
        s.running_batch = SimpleNamespace(is_empty=lambda: False)
        self.assertFalse(s._can_coalesce_idle_ingress())
        s.running_batch = SimpleNamespace(is_empty=lambda: True)

        # Receiver pending work blocks coalescing
        s.request_receiver = SimpleNamespace(has_pending=lambda: True)
        self.assertFalse(s._can_coalesce_idle_ingress())
        s.request_receiver = SimpleNamespace(has_pending=lambda: False)

        # Paused scheduler blocks coalescing
        s.pause_state.paused = True
        self.assertFalse(s._can_coalesce_idle_ingress())

    def test_poll_timeout_rounds_up_sub_millisecond_remainder(self):
        # Advance 500 ns between setting deadline_ns and computing rem_ns;
        # a 20.0 ms window should still poll for 20 ms rather than truncating to 19 ms.
        ticks = iter([1_000_000_000, 1_000_000_500])
        sock = _FakeZmqPullSocket([_make_gen_req("r0")], [])
        receiver = _make_receiver(
            sock, idle_coalesce_ms=20.0, idle_coalesce_target_bs=4
        )
        with patch(
            "sglang.srt.managers.scheduler_components.request_receiver.time.monotonic_ns",
            side_effect=lambda: next(ticks),
        ):
            got = receiver.recv_requests()
        self.assertEqual([r.rid for r in got], ["r0"])
        self.assertEqual(sock.poll_calls, [(20, zmq.POLLIN)])

    def test_late_readable_packet_after_deadline_stays_queued(self):
        cases = [
            ("sub_ms_rounds_up_to_1ms", 0.25, 1, 500_000),
            ("late_10ms_poll_wakeup", 10.0, 10, 10_500_000),
        ]
        for name, window_ms, expected_timeout_ms, elapsed_ns in cases:
            with self.subTest(case=name):
                now_ns = [1_000_000_000]

                def _advance_clock(_timeout, delta=elapsed_ns, clock=now_ns):
                    clock[0] += delta

                sock = _FakeZmqPullSocket(
                    [_make_gen_req("r0")],
                    [[_make_gen_req("r1")]],
                    on_poll=_advance_clock,
                )
                receiver = _make_receiver(
                    sock, idle_coalesce_ms=window_ms, idle_coalesce_target_bs=4
                )
                with patch(
                    "sglang.srt.managers.scheduler_components.request_receiver.time.monotonic_ns",
                    side_effect=lambda clock=now_ns: clock[0],
                ):
                    got = receiver.recv_requests()
                self.assertEqual([r.rid for r in got], ["r0"])
                self.assertEqual(sock.poll_calls, [(expected_timeout_ms, zmq.POLLIN)])
                self.assertEqual(sock.remaining_count, 1)
                self.assertEqual(sock.recv().rid, "r1")

    def test_cli_and_validation_guards(self):
        def _parse_and_check(extra_flags):
            sa = prepare_server_args(
                [
                    "--model-path",
                    "dummy",
                    "--served-model-name",
                    "dummy",
                    "--page-size",
                    "1",
                    "--chunked-prefill-size",
                    "8192",
                    *extra_flags,
                ]
            )
            sa.resolve_once()
            sa.check_server_args()
            return sa

        sa = _parse_and_check(["--idle-prefill-coalesce-ms", "20"])
        self.assertEqual(sa.idle_prefill_coalesce_ms, 20.0)

        with self.assertRaisesRegex(ValueError, "idle-prefill-coalesce-ms"):
            _parse_and_check(["--idle-prefill-coalesce-ms", "-5"])

        with self.assertRaisesRegex(ValueError, "attn-dp-size"):
            _parse_and_check(
                [
                    "--tp-size",
                    "2",
                    "--attn-dp-size",
                    "2",
                    "--idle-prefill-coalesce-ms",
                    "20",
                ]
            )

        with (
            envs.SGLANG_RUST_SERVER.override(True),
            self.assertRaisesRegex(ValueError, "SGLANG_RUST_SERVER"),
        ):
            _parse_and_check(["--idle-prefill-coalesce-ms", "20"])

        with self.assertRaisesRegex(AssertionError, "idle-prefill-coalesce-ms"):
            _parse_and_check(
                [
                    "--pp-size",
                    "2",
                    "--disable-overlap-schedule",
                    "--idle-prefill-coalesce-ms",
                    "20",
                ]
            )


class TestRequestReceiverIdleCoalesceTP2(CustomTestCase):
    def test_tp2_broadcasts_identical_coalesced_batch(self):
        with TemporaryDirectory() as directory:
            fork_ranks(
                _tp2_coalesce_worker,
                args=(str(Path(directory) / "gloo-init"),),
                nprocs=2,
            )


if __name__ == "__main__":
    unittest.main()
