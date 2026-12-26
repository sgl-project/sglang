"""PD parallel samples use independent matched rooms without a warmup transfer."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.base.conn import KVPoll  # noqa: E402
from sglang.srt.disaggregation.common.conn import (  # noqa: E402
    CommonKVManager,
    CommonKVSender,
)
from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.disaggregation.utils import _apply_metadata_gate  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    GenerateReqInput,
    derive_parallel_sample_bootstrap_room,
)
from sglang.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402
from sglang.srt.runtime_context import get_context  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _PastTheGuard(Exception):
    """Raised by the stubbed state init: the request got past the n > 1 check."""


def _make_tm(mode: DisaggregationMode, num_dp_ranks: int = 1) -> TokenizerManager:
    tm = TokenizerManager.__new__(TokenizerManager)
    tm.disaggregation_mode = mode
    tm.elastic_worker_count = num_dp_ranks
    tm.auto_create_handle_loop = MagicMock()
    tm.enable_priority_scheduling = False
    tm._init_req_state = MagicMock(side_effect=_PastTheGuard)
    return tm


def _request(
    n: int,
    bootstrap_host=None,
    bootstrap_room=None,
    routed_dp_rank=None,
    disagg_prefill_dp_rank=None,
) -> GenerateReqInput:
    return GenerateReqInput(
        input_ids=[1, 2, 3],
        sampling_params={"n": n, "max_new_tokens": 4},
        bootstrap_host=bootstrap_host,
        bootstrap_room=bootstrap_room,
        routed_dp_rank=routed_dp_rank,
        disagg_prefill_dp_rank=disagg_prefill_dp_rank,
    )


def _submit(
    tm: TokenizerManager,
    obj: GenerateReqInput,
    transfer_backend: str = "mooncake",
    num_dp_ranks: int = 1,
    load_balance_method: str = "follow_bootstrap_room",
) -> None:
    async def drive():
        await tm.generate_request(obj).__anext__()

    disagg = SimpleNamespace(disaggregation_transfer_backend=transfer_backend)
    parallel = SimpleNamespace(
        num_dp_ranks=num_dp_ranks,
        load_balance_method=load_balance_method,
    )
    with (
        patch("sglang.srt.managers.tokenizer_manager.get_disagg", return_value=disagg),
        patch(
            "sglang.srt.managers.tokenizer_manager.get_parallel", return_value=parallel
        ),
    ):
        asyncio.run(drive())


class TestParallelSamplingUnderPD(CustomTestCase):
    def test_n_gt_1_passes_on_prefill_and_decode(self):
        for mode in (DisaggregationMode.PREFILL, DisaggregationMode.DECODE):
            with self.subTest(mode=mode.value):
                with self.assertRaises(_PastTheGuard):
                    _submit(_make_tm(mode), _request(n=2, bootstrap_host="10.0.0.1"))

    def test_n_gt_1_passes_without_disaggregation(self):
        with self.assertRaises(_PastTheGuard):
            _submit(_make_tm(DisaggregationMode.NULL), _request(n=2))

    def test_n_eq_1_passes_under_disaggregation(self):
        with self.assertRaises(_PastTheGuard):
            _submit(
                _make_tm(DisaggregationMode.PREFILL),
                _request(n=1, bootstrap_host="10.0.0.1"),
            )

    def test_n_gt_1_hostless_passes_on_prefill(self):
        # A request naming no decode is answered by the prefill alone and opens
        # no handshake (test_disaggregation_basic sends such an n=2 request).
        with self.assertRaises(_PastTheGuard):
            _submit(_make_tm(DisaggregationMode.PREFILL), _request(n=2))

    def test_n_gt_1_passes_on_fake_transfer_backend(self):
        with self.assertRaises(_PastTheGuard):
            _submit(
                _make_tm(DisaggregationMode.DECODE),
                _request(n=2, bootstrap_host="10.0.0.1"),
                transfer_backend="fake",
            )

    def test_dp_pin_preserved_for_power_of_two_dp_and_rejected_on_mismatch(self):
        # Power-of-two DP=2 with routed_dp_rank=0 and room=100 preserves mod 2 == 0
        # across all derived sample rooms.
        with self.assertRaises(_PastTheGuard):
            _submit(
                _make_tm(DisaggregationMode.PREFILL, num_dp_ranks=2),
                _request(
                    n=3,
                    bootstrap_host="10.0.0.1",
                    bootstrap_room=100,
                    routed_dp_rank=0,
                ),
                num_dp_ranks=2,
            )

        # Non-power-of-two DP=3 where a derived child room maps to a different rank
        # is rejected before dispatch instead of failing mid-transfer.
        with self.assertRaisesRegex(ValueError, "follow_bootstrap_room"):
            _submit(
                _make_tm(DisaggregationMode.PREFILL, num_dp_ranks=3),
                _request(
                    n=3,
                    bootstrap_host="10.0.0.1",
                    bootstrap_room=99,
                    routed_dp_rank=0,
                ),
                num_dp_ranks=3,
            )

        # Hostless one-token prefill answers locally (no peer transfer), so
        # room modulus mismatch against routed_dp_rank must not be rejected.
        with self.assertRaises(_PastTheGuard):
            _submit(
                _make_tm(DisaggregationMode.PREFILL, num_dp_ranks=2),
                GenerateReqInput(
                    input_ids=[1, 2, 3],
                    sampling_params={"n": 2, "max_new_tokens": 1},
                    bootstrap_host=None,
                    bootstrap_room=100,
                    routed_dp_rank=1,
                ),
                num_dp_ranks=2,
            )

    def test_duplicate_and_zero_rooms_rejected_before_dispatch(self):
        # Duplicate per-prompt rooms ([100, 100]) with n=2 would send four
        # samples through two KV rooms; reject before dispatch on P and D.
        for mode in (DisaggregationMode.PREFILL, DisaggregationMode.DECODE):
            with self.subTest(mode=mode.value, case="duplicate"):
                with self.assertRaisesRegex(ValueError, "Duplicate bootstrap_room"):
                    _submit(
                        _make_tm(mode),
                        GenerateReqInput(
                            input_ids=[[1, 2], [3, 4]],
                            sampling_params={"n": 2, "max_new_tokens": 4},
                            bootstrap_host="10.0.0.1",
                            bootstrap_room=[100, 100],
                        ),
                    )
            with self.subTest(mode=mode.value, case="zero_sentinel"):
                with self.assertRaisesRegex(ValueError, "bootstrap_room=0"):
                    _submit(
                        _make_tm(mode),
                        GenerateReqInput(
                            input_ids=[1, 2, 3],
                            sampling_params={"n": 2, "max_new_tokens": 4},
                            bootstrap_host="10.0.0.1",
                            bootstrap_room=[0],
                        ),
                    )


def test_scalar_rooms_do_not_consume_adjacent_caller_ids_and_match_rust():
    # Golden vectors shared with rust/sglang-server/src/message/request.rs.
    assert derive_parallel_sample_bootstrap_room(100, 0) == 100
    assert derive_parallel_sample_bootstrap_room(100, 1) == 7826182628348269668
    assert derive_parallel_sample_bootstrap_room(100, 2) == 5448640233849194596
    assert derive_parallel_sample_bootstrap_room(101, 1) == 5808139794038648933
    assert derive_parallel_sample_bootstrap_room(12345, 1) == 3705696670676367417
    assert derive_parallel_sample_bootstrap_room(12345, 2) == 4239578640574701625

    req_a = GenerateReqInput(
        input_ids=[1, 2],
        sampling_params={"n": 2, "max_new_tokens": 4},
        bootstrap_host="10.0.0.1",
        bootstrap_room=100,
    )
    req_b = GenerateReqInput(
        input_ids=[3, 4],
        sampling_params={"n": 2, "max_new_tokens": 4},
        bootstrap_host="10.0.0.1",
        bootstrap_room=101,
    )
    req_a.normalize_batch_and_arguments()
    req_b.normalize_batch_and_arguments()
    assert 101 not in req_a.bootstrap_room
    assert set(req_a.bootstrap_room).isdisjoint(req_b.bootstrap_room)
    for dp in (2, 4, 8, 16, 64, 1024):
        assert all(room % dp == 100 % dp for room in req_a.bootstrap_room)


def _drive_batch_fanout(
    mode: DisaggregationMode,
    request: GenerateReqInput,
    transfer_backend: str = "mooncake",
):
    async def run():
        request.normalize_batch_and_arguments()
        tm = _make_tm(mode)
        tm.mm_processor = None
        tm.rid_to_state = {}
        sent = []

        def init_state(obj):
            tm.rid_to_state[obj.rid] = SimpleNamespace(
                time_stats=MagicMock(),
                lora_released=False,
                mm_shm_cache_gen=None,
                unsent_dp_rank=None,
                unsent_tokens=0,
            )

        async def tokenize(obj):
            return SimpleNamespace(
                rid=obj.rid,
                input_ids=obj.input_ids,
                bootstrap_room=obj.bootstrap_room,
                mm_inputs=None,
                sampling_params=SamplingParams(**obj.sampling_params),
            )

        async def send(obj):
            sent.append(obj)

        async def dispatch(coroutine, *_args):
            await coroutine

        async def wait(obj, _request, *, state):
            yield {"meta_info": {"id": obj.rid}}

        tm._init_req_state = init_state
        tm._tokenize_one_request = tokenize
        tm._send_one_request = send
        tm._send_with_disconnect_monitor = dispatch
        tm._wait_one_response = wait
        for rid in request.rid:
            init_state(SimpleNamespace(rid=rid))
        states = dict(tm.rid_to_state)
        disagg = SimpleNamespace(disaggregation_transfer_backend=transfer_backend)
        with patch(
            "sglang.srt.managers.tokenizer_manager.get_disagg", return_value=disagg
        ):
            output = [
                row async for row in tm._handle_batch_request(request, None, states)
            ]
        return sent, output

    return asyncio.run(run())


@pytest.mark.parametrize(
    "mode", [DisaggregationMode.PREFILL, DisaggregationMode.DECODE]
)
@pytest.mark.parametrize("rooms", [12345, [12345, 12346]])
@pytest.mark.parametrize("stream", [False, True])
def test_fanout_uses_all_normalized_rooms_without_warmup(mode, rooms, stream):
    def run_once():
        request = GenerateReqInput(
            input_ids=[[1, 2], [3, 4]],
            sampling_params={"n": 2, "max_new_tokens": 8},
            bootstrap_host="10.0.0.1",
            bootstrap_port=8998,
            bootstrap_room=rooms,
            stream=stream,
        )
        sent, output = _drive_batch_fanout(mode, request)
        expected = [
            request.bootstrap_room[i + sample * 2]
            for i in range(2)
            for sample in range(2)
        ]
        assert len(set(expected)) == 4
        assert [item.bootstrap_room for item in sent] == expected
        assert all(item.sampling_params.max_new_tokens == 8 for item in sent)
        assert len({item.rid for item in sent}) == 4
        if stream:
            assert sorted(row["index"] for row in output) == list(range(4))
        else:
            assert len(output[0]) == 4
        return expected

    # Both independently normalized sides must derive the same room identifiers.
    assert run_once() == run_once()


def test_hostless_prefill_retains_prefix_warmup():
    request = GenerateReqInput(
        input_ids=[1, 2, 3],
        sampling_params={"n": 2, "max_new_tokens": 8},
        bootstrap_host=None,
    )
    sent, _ = _drive_batch_fanout(DisaggregationMode.PREFILL, request)
    # 1 warmup (max_new_tokens == 0) + 2 parallel samples (max_new_tokens == 8).
    assert [item.sampling_params.max_new_tokens for item in sent] == [0, 8, 8]


def test_parallel_sample_rooms_isolate_kv_handshake_status_lifecycle():
    import torch

    prefill_req = GenerateReqInput(
        input_ids=[1, 2, 3],
        sampling_params={"n": 2, "max_new_tokens": 8},
        bootstrap_host="10.0.0.1",
        bootstrap_port=8998,
        bootstrap_room=100,
    )
    decode_req = GenerateReqInput(
        input_ids=[1, 2, 3],
        sampling_params={"n": 2, "max_new_tokens": 8},
        bootstrap_host="10.0.0.1",
        bootstrap_port=8998,
        bootstrap_room=100,
    )
    p_sent, _ = _drive_batch_fanout(DisaggregationMode.PREFILL, prefill_req)
    d_sent, _ = _drive_batch_fanout(DisaggregationMode.DECODE, decode_req)
    p_rooms = [item.bootstrap_room for item in p_sent]
    d_rooms = [item.bootstrap_room for item in d_sent]
    assert p_rooms == d_rooms
    assert len(set(p_rooms)) == 2

    # Exercise real CommonKVManager + CommonKVSender bootstrap under
    # follow_bootstrap_room (DP=2) and decode's _apply_metadata_gate.
    kv_args = SimpleNamespace(
        page_size=1,
        engine_rank=0,
        watermark_policy=None,
        kv_cache_dtype_str="auto",
        kv_layout=None,
        kv_item_lens=[],
        state_types=[],
        system_dp_rank=0,
        pp_rank=0,
    )
    with (
        get_context().override_server_args(
            disaggregation_transfer_backend="mooncake",
            dp_size=2,
            load_balance_method="follow_bootstrap_room",
        ) as server_args,
        get_context().parallel.override(
            attn_tp_rank=0,
            attn_cp_rank=0,
            attn_dcp_rank=0,
            attn_dp_rank=0,
            pp_rank=0,
            pp_group=None,
        ),
        patch(
            "sglang.srt.disaggregation.common.conn.get_local_ip_auto",
            return_value="127.0.0.1",
        ),
        patch(
            "sglang.srt.disaggregation.common.conn.get_zmq_socket_on_host",
            return_value=(0, None),
        ),
        patch.object(CommonKVManager, "register_to_bootstrap"),
    ):
        kv_mgr = CommonKVManager(kv_args, DisaggregationMode.PREFILL, server_args)
        try:
            senders = []
            for room in p_rooms:
                sender = CommonKVSender(
                    mgr=kv_mgr,
                    bootstrap_addr="10.0.0.1:8998",
                    bootstrap_room=room,
                    req_has_disagg_prefill_dp_rank=False,
                )
                assert kv_mgr.check_status(room) == KVPoll.Bootstrapping
                senders.append(sender)

            room0, room1 = p_rooms
            kv_mgr.update_status(room0, KVPoll.WaitingForInput)
            kv_mgr.update_status(room1, KVPoll.WaitingForInput)
            kv_mgr.update_status(room0, KVPoll.Success)
            assert kv_mgr.check_status(room0) == KVPoll.Success
            assert kv_mgr.check_status(room1) == KVPoll.WaitingForInput

            # Decode metadata gate passes non-zero rooms without downgrading to Transferring.
            metadata_buffers = SimpleNamespace(
                bootstrap_room=torch.tensor([[room0], [room1]], dtype=torch.int64)
            )
            decode_reqs = [
                SimpleNamespace(
                    metadata_buffer_index=0,
                    req=SimpleNamespace(
                        bootstrap_host="10.0.0.1", kv_receiver=object()
                    ),
                ),
                SimpleNamespace(
                    metadata_buffer_index=1,
                    req=SimpleNamespace(
                        bootstrap_host="10.0.0.1", kv_receiver=object()
                    ),
                ),
            ]
            polls = [int(KVPoll.Success), int(KVPoll.WaitingForInput)]
            _apply_metadata_gate(polls, decode_reqs, metadata_buffers)
            assert polls == [int(KVPoll.Success), int(KVPoll.WaitingForInput)]

            # Clearing room0 on conclusion must not disturb room1.
            kv_mgr.request_status.pop(room0)
            assert kv_mgr.check_status(room1) == KVPoll.WaitingForInput
            kv_mgr.update_status(room1, KVPoll.Success)
            polls = [int(KVPoll.Success)]
            _apply_metadata_gate(polls, [decode_reqs[1]], metadata_buffers)
            assert polls == [int(KVPoll.Success)]
        finally:
            kv_mgr._zmq_ctx.term()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
