"""PD parallel samples use independent matched rooms without a warmup transfer."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from starlette.requests import Request as StarletteRequest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.base.conn import KVPoll  # noqa: E402
from sglang.srt.disaggregation.common.conn import (  # noqa: E402
    CommonKVManager,
    CommonKVSender,
)
from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    GenerateReqInput,
    TokenizedGenerateReqInput,
    derive_parallel_sample_bootstrap_room,
)
from sglang.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402
from sglang.srt.runtime_context import get_context  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _PastTheGuard(Exception):
    """Raised by the stubbed state init: the request got past the n > 1 check."""


def _noop(*_args, **_kwargs):
    return None


def _raise_past_guard(*_args, **_kwargs):
    raise _PastTheGuard


def _make_tm(mode: DisaggregationMode, num_dp_ranks: int = 1) -> TokenizerManager:
    tm = TokenizerManager.__new__(TokenizerManager)
    tm.disaggregation_mode = mode
    tm.elastic_worker_count = num_dp_ranks
    tm.auto_create_handle_loop = _noop
    tm.enable_priority_scheduling = False
    tm.enable_trace = False
    tm.rid_to_state = {}
    tm._init_req_state = _raise_past_guard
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
    with get_context().override_server_args(
        disaggregation_transfer_backend=transfer_backend,
        dp_size=num_dp_ranks,
        load_balance_method=load_balance_method,
    ):
        asyncio.run(tm.generate_request(obj).__anext__())


class TestParallelSamplingUnderPD(CustomTestCase):
    def test_n_gt_1_passes_on_prefill_and_decode(self):
        for mode in (DisaggregationMode.PREFILL, DisaggregationMode.DECODE):
            with self.subTest(mode=mode.value):
                with self.assertRaises(_PastTheGuard):
                    _submit(
                        _make_tm(mode),
                        _request(n=2, bootstrap_host="10.0.0.1", bootstrap_room=100),
                    )

    def test_n_gt_1_passes_without_disaggregation(self):
        with self.assertRaises(_PastTheGuard):
            _submit(_make_tm(DisaggregationMode.NULL), _request(n=2))

    def test_n_eq_1_passes_under_disaggregation(self):
        with self.assertRaises(_PastTheGuard):
            _submit(
                _make_tm(DisaggregationMode.PREFILL),
                _request(n=1, bootstrap_host="10.0.0.1", bootstrap_room=100),
            )

    def test_n_gt_1_hostless_passes_on_prefill(self):
        with self.assertRaises(_PastTheGuard):
            _submit(_make_tm(DisaggregationMode.PREFILL), _request(n=2))

    def test_n_gt_1_passes_on_fake_transfer_backend_and_preserves_traceparent(self):
        tm = _make_tm(DisaggregationMode.DECODE)
        with self.assertRaises(_PastTheGuard):
            _submit(
                tm,
                _request(n=2, bootstrap_host="10.0.0.1", bootstrap_room=0),
                transfer_backend="fake",
            )

        # Fake-backend validation must not touch obj[i] before _init_req_state
        # extracts HTTP traceparent onto the parent request.
        del tm._init_req_state
        tm.enable_trace = True
        trace_id = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
        raw_req = StarletteRequest(
            {"type": "http", "headers": [(b"traceparent", trace_id.encode())]}
        )
        req = _request(n=2, bootstrap_host="10.0.0.1")
        with get_context().override_server_args(disaggregation_transfer_backend="fake"):
            req.normalize_batch_and_arguments()
            tm._validate_pd_parallel_sample_rooms(req)
            tm._init_req_state(req, raw_req)
        self.assertEqual(req[0].external_trace_header, {"traceparent": trace_id})
        self.assertEqual(req[1].external_trace_header, {"traceparent": trace_id})

    def test_dp_pin_preserved_for_power_of_two_dp_and_rejected_on_mismatch(self):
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

    def test_invalid_rooms_rejected_before_dispatch(self):
        cases = (
            ("Duplicate bootstrap_room", [[1, 2], [3, 4]], [100, 100]),
            ("bootstrap_room=0", [1, 2, 3], [0]),
            ("length of bootstrap_room", [[1, 2], [3, 4]], [100]),
            ("length of bootstrap_room", [1, 2, 3], [100, 101]),
        )
        for mode in (DisaggregationMode.PREFILL, DisaggregationMode.DECODE):
            for pattern, input_ids, rooms in cases:
                with self.subTest(mode=mode.value, pattern=pattern, rooms=rooms):
                    with self.assertRaisesRegex(ValueError, pattern):
                        _submit(
                            _make_tm(mode),
                            GenerateReqInput(
                                input_ids=input_ids,
                                sampling_params={"n": 2, "max_new_tokens": 4},
                                bootstrap_host="10.0.0.1",
                                bootstrap_room=rooms,
                            ),
                        )


def test_scalar_rooms_do_not_consume_adjacent_caller_ids_and_match_rust():
    assert derive_parallel_sample_bootstrap_room(100, 0) == 100
    assert derive_parallel_sample_bootstrap_room(100, 1) == 7826182628348269668
    assert derive_parallel_sample_bootstrap_room(100, 2) == 5448640233849194596
    assert derive_parallel_sample_bootstrap_room(101, 1) == 5808139794038648933
    assert derive_parallel_sample_bootstrap_room(12345, 1) == 3705696670676367417
    assert derive_parallel_sample_bootstrap_room(12345, 2) == 4239578640574701625

    req_a = _request(n=2, bootstrap_host="10.0.0.1", bootstrap_room=100)
    req_b = _request(n=2, bootstrap_host="10.0.0.1", bootstrap_room=101)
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
        del tm._init_req_state
        tm.mm_processor = None
        sent = []

        async def tokenize(obj):
            return TokenizedGenerateReqInput(
                rid=obj.rid,
                input_text="",
                input_ids=obj.input_ids,
                input_embeds=None,
                mm_inputs=None,
                token_type_ids=None,
                sampling_params=SamplingParams(**obj.sampling_params),
                return_logprob=False,
                logprob_start_len=-1,
                top_logprobs_num=0,
                token_ids_logprob=None,
                stream=obj.stream,
                bootstrap_room=obj.bootstrap_room,
            )

        async def send(obj):
            sent.append(obj)

        async def dispatch(coroutine, *_args):
            await coroutine

        async def wait(obj, _request, *, state):
            yield {"meta_info": {"id": obj.rid}}

        tm._tokenize_one_request = tokenize
        tm._send_one_request = send
        tm._send_with_disconnect_monitor = dispatch
        tm._wait_one_response = wait
        tm._init_req_state(request, None)
        states = dict(tm.rid_to_state)
        with get_context().override_server_args(
            disaggregation_transfer_backend=transfer_backend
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
        request.bootstrap_room[i + sample * 2] for i in range(2) for sample in range(2)
    ]
    assert len(set(expected)) == 4
    assert [item.bootstrap_room for item in sent] == expected
    assert all(item.sampling_params.max_new_tokens == 8 for item in sent)
    assert len({item.rid for item in sent}) == 4
    if stream:
        assert sorted(row["index"] for row in output) == list(range(4))
    else:
        assert len(output[0]) == 4


def test_hostless_prefill_retains_prefix_warmup():
    sent, _ = _drive_batch_fanout(
        DisaggregationMode.PREFILL, _request(n=2, bootstrap_host=None)
    )
    assert [item.sampling_params.max_new_tokens for item in sent] == [0, 4, 4]


def test_parallel_sample_rooms_isolate_kv_handshake_status_lifecycle():
    p_sent, _ = _drive_batch_fanout(
        DisaggregationMode.PREFILL,
        _request(n=2, bootstrap_host="10.0.0.1", bootstrap_room=100),
    )
    d_sent, _ = _drive_batch_fanout(
        DisaggregationMode.DECODE,
        _request(n=2, bootstrap_host="10.0.0.1", bootstrap_room=100),
    )
    p_rooms = [item.bootstrap_room for item in p_sent]
    assert p_rooms == [item.bootstrap_room for item in d_sent]
    assert len(set(p_rooms)) == 2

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
            for room in p_rooms:
                CommonKVSender(
                    mgr=kv_mgr,
                    bootstrap_addr="10.0.0.1:8998",
                    bootstrap_room=room,
                    req_has_disagg_prefill_dp_rank=False,
                )
                assert kv_mgr.check_status(room) == KVPoll.Bootstrapping

            room0, room1 = p_rooms
            kv_mgr.update_status(room0, KVPoll.WaitingForInput)
            kv_mgr.update_status(room1, KVPoll.WaitingForInput)
            kv_mgr.update_status(room0, KVPoll.Success)
            assert kv_mgr.check_status(room0) == KVPoll.Success
            assert kv_mgr.check_status(room1) == KVPoll.WaitingForInput
        finally:
            kv_mgr._zmq_ctx.term()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
