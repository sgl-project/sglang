"""PD parallel samples use independent matched rooms without a warmup transfer."""

import asyncio
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.managers.io_struct import GenerateReqInput  # noqa: E402
from sglang.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _PastTheGuard(Exception):
    """Raised by the stubbed state init: the request got past the n > 1 check."""


def _make_tm(mode: DisaggregationMode) -> TokenizerManager:
    tm = TokenizerManager.__new__(TokenizerManager)
    tm.disaggregation_mode = mode
    tm.auto_create_handle_loop = MagicMock()
    tm.enable_priority_scheduling = False
    tm._init_req_state = MagicMock(side_effect=_PastTheGuard)
    return tm


def _request(n: int, bootstrap_host=None) -> GenerateReqInput:
    return GenerateReqInput(
        input_ids=[1, 2, 3],
        sampling_params={"n": n, "max_new_tokens": 4},
        bootstrap_host=bootstrap_host,
    )


def _submit(
    tm: TokenizerManager, obj: GenerateReqInput, transfer_backend: str = "mooncake"
) -> None:
    async def drive():
        await tm.generate_request(obj).__anext__()

    disagg = SimpleNamespace(disaggregation_transfer_backend=transfer_backend)
    with patch("sglang.srt.managers.tokenizer_manager.get_disagg", return_value=disagg):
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


@pytest.mark.parametrize(
    "mode", [DisaggregationMode.PREFILL, DisaggregationMode.DECODE]
)
@pytest.mark.parametrize("rooms", [12345, [12345, 12346], [12345, 12345]])
@pytest.mark.parametrize("stream", [False, True])
def test_fanout_uses_all_normalized_rooms_without_warmup(mode, rooms, stream):
    async def run():
        request = GenerateReqInput(
            input_ids=[[1, 2], [3, 4]],
            sampling_params={"n": 2, "max_new_tokens": 8},
            bootstrap_host="10.0.0.1",
            bootstrap_port=8998,
            bootstrap_room=rooms,
            stream=stream,
        )
        request.normalize_batch_and_arguments()
        tm = TokenizerManager.__new__(TokenizerManager)
        tm.disaggregation_mode = mode
        tm.mm_processor = None
        tm.rid_to_state = {}
        sent = []

        def init_state(obj):
            tm.rid_to_state[obj.rid] = SimpleNamespace(
                time_stats=MagicMock(), lora_released=False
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
        output = [row async for row in tm._handle_batch_request(request, None, states)]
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
    assert asyncio.run(run()) == asyncio.run(run())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
