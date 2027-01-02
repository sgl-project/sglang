"""TokenizerManager routes parallel-sampling (n > 1) follow-ups to the DP rank
that warmed the prompt prefix cache.

Under --dp-size > 1, each DP rank maintains its own prefix cache. For n > 1,
TokenizerManager._handle_batch_request sends a max_new_tokens=0 warmup request
first so the prompt is populated in the prefix cache, then fans out n sample
requests. Without propagating the warmup's DP rank to the samples, the
DataParallelController spreads them across other ranks whose caches are cold,
causing redundant prefill compute.
"""

import asyncio
import copy
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers import io_struct
from sglang.srt.managers.data_parallel_controller import (
    DataParallelController,
    DPBudget,
    LoadBalanceMethod,
)
from sglang.srt.managers.io_struct import (
    GenerateReqInput,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.tokenizer_manager import (
    APIServerReqTimeStats,
    ReqState,
    TokenizerManager,
)
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_pickle_ipc = patch.object(io_struct, "_USE_PICKLE_IPC", True)


def setUpModule():
    _pickle_ipc.start()


def tearDownModule():
    _pickle_ipc.stop()


def _make_controller(num_dp_ranks: int) -> DataParallelController:
    ctl = DataParallelController.__new__(DataParallelController)
    ctl.workers = [MagicMock(name=f"worker_{i}") for i in range(num_dp_ranks)]
    ctl.max_dp_size = num_dp_ranks
    ctl.launch_dp_size = num_dp_ranks
    ctl.dp_active = [True] * num_dp_ranks
    ctl.status = [True] * num_dp_ranks
    ctl._active_workers = list(range(num_dp_ranks))
    ctl._active_count_cache = num_dp_ranks
    ctl._draining_slots = set()
    ctl.load_balance_method = LoadBalanceMethod.ROUND_ROBIN
    ctl.round_robin_counter = 0
    ctl.health_round_robin_counter = 0
    ctl.dp_budget = DPBudget(num_dp_ranks=num_dp_ranks)
    return ctl


def _make_tm(num_dp_ranks: int) -> TokenizerManager:
    tm = TokenizerManager.__new__(TokenizerManager)
    tm.elastic_worker_count = num_dp_ranks
    tm._elastic_shrink_retiring = set()
    tm.mm_processor = None
    tm.shm_feature_writer = None
    tm.unsent_to_ranks = None
    tm.rid_to_state = {}
    tm._init_req_state = lambda req_obj: tm.rid_to_state.__setitem__(
        req_obj.rid,
        ReqState(
            out_list=[],
            finished=False,
            event=asyncio.Event(),
            obj=req_obj,
            time_stats=APIServerReqTimeStats(),
        ),
    )

    async def _tokenize(objs):
        return [
            TokenizedGenerateReqInput(
                rid=o.rid,
                input_text=o.text or "",
                input_ids=list(o.input_ids),
                mm_inputs=None,
                token_type_ids=None,
                sampling_params=SamplingParams(
                    n=o.sampling_params.get("n", 1),
                    max_new_tokens=o.sampling_params.get("max_new_tokens", 8),
                ),
                return_logprob=False,
                logprob_start_len=-1,
                top_logprobs_num=0,
                token_ids_logprob=None,
                stream=o.stream,
                input_embeds=None,
                routed_dp_rank=o.routed_dp_rank,
            )
            for o in objs
        ]

    async def _send_with_monitor(coro, tmp_obj, request):
        return await coro

    tm._tokenize_batch_requests_concurrent = _tokenize
    tm._send_with_disconnect_monitor = _send_with_monitor
    return tm


def _run_batch(
    tm: TokenizerManager,
    ctl: DataParallelController,
    obj: GenerateReqInput,
    *,
    disable_radix_cache: bool = False,
    on_after_warmup=None,
    on_after_sample_send=None,
):
    """Drive _handle_batch_request through DataParallelController.round_robin_scheduler."""
    obj.normalize_batch_and_arguments()
    dispatched: list[tuple[int, TokenizedGenerateReqInput]] = []
    rid_to_rank: dict[str, int] = {}

    # Capture which worker socket receives each request.
    for rank, worker in enumerate(ctl.workers):

        def _record(req, _rank=rank, **_kwargs):
            dispatched.append((_rank, copy.copy(req)))
            rid_to_rank[req.rid] = _rank

        worker.send_pyobj.side_effect = _record

    sample_send_count = 0

    async def _send_one(tokenized_obj: TokenizedGenerateReqInput):
        nonlocal sample_send_count
        is_sample = tokenized_obj.sampling_params.max_new_tokens > 0
        ctl.round_robin_scheduler(tokenized_obj)
        if is_sample:
            if on_after_sample_send is not None:
                on_after_sample_send(sample_send_count, tokenized_obj)
            sample_send_count += 1

    async def _wait_one(req_obj, request=None, *, state=None):
        rank = rid_to_rank[req_obj.rid]
        if state is not None:
            state.finished = True
        tm.rid_to_state.pop(req_obj.rid, None)
        if on_after_warmup is not None and len(dispatched) == 1:
            on_after_warmup(rank)
        yield {"text": "", "meta_info": {"id": req_obj.rid, "dp_rank": rank}}

    tm._send_one_request = _send_one
    tm._wait_one_response = _wait_one

    async def _drive():
        states = {}
        rids = obj.rid if isinstance(obj.rid, list) else [obj.rid]
        for idx, rid in enumerate(rids):
            sub_obj = obj[idx] if isinstance(obj.rid, list) else obj
            tm._init_req_state(sub_obj)
            states[rid] = tm.rid_to_state[rid]
        gen = tm._handle_batch_request(obj, None, states)
        try:
            return await anext(gen)
        finally:
            await gen.aclose()

    mem = SimpleNamespace(disable_radix_cache=disable_radix_cache)
    with patch("sglang.srt.managers.tokenizer_manager.get_memory", return_value=mem):
        outputs = asyncio.run(_drive())
    return outputs, dispatched


class TestDPParallelSamplingRouting(CustomTestCase):
    def test_n_gt_1_samples_route_to_warmup_dp_rank_via_controller(self):
        ctl = _make_controller(num_dp_ranks=2)
        tm = _make_tm(num_dp_ranks=2)

        # Request 1: warmup lands on rank 0 -> all 4 samples must route to rank 0.
        req1 = GenerateReqInput(
            input_ids=[1, 2, 3, 4],
            sampling_params={"n": 4, "max_new_tokens": 8},
        )
        outputs1, dispatched1 = _run_batch(tm, ctl, req1)
        self.assertEqual(len(outputs1), 4)
        warmup1_rank, warmup1_req = dispatched1[0]
        self.assertEqual(warmup1_req.sampling_params.max_new_tokens, 0)
        self.assertEqual(warmup1_rank, 0)
        sample1_ranks = [rank for rank, _ in dispatched1[1:]]
        sample1_pins = [req.routed_dp_rank for _, req in dispatched1[1:]]
        self.assertEqual(sample1_ranks, [0, 0, 0, 0])
        self.assertEqual(sample1_pins, [0, 0, 0, 0])

        # Request 2: round_robin sends warmup to rank 1 -> all 4 samples route to rank 1.
        req2 = GenerateReqInput(
            input_ids=[5, 6, 7, 8],
            sampling_params={"n": 4, "max_new_tokens": 8},
        )
        outputs2, dispatched2 = _run_batch(tm, ctl, req2)
        self.assertEqual(len(outputs2), 4)
        warmup2_rank, _ = dispatched2[0]
        self.assertEqual(warmup2_rank, 1)
        self.assertEqual([rank for rank, _ in dispatched2[1:]], [1, 1, 1, 1])

    def test_batch_with_n_gt_1_routes_each_item_to_its_own_warmup_rank(self):
        ctl = _make_controller(num_dp_ranks=2)
        tm = _make_tm(num_dp_ranks=2)

        req = GenerateReqInput(
            input_ids=[[1, 2, 3], [4, 5, 6]],
            sampling_params={"n": 3, "max_new_tokens": 8},
        )
        outputs, dispatched = _run_batch(tm, ctl, req)
        self.assertEqual(len(outputs), 6)
        # First 2 dispatches are warmups: item 0 -> rank 0, item 1 -> rank 1.
        self.assertEqual([rank for rank, _ in dispatched[:2]], [0, 1])
        # Next 3 dispatches are item 0's samples (-> rank 0), last 3 are item 1's (-> rank 1).
        self.assertEqual([rank for rank, _ in dispatched[2:5]], [0, 0, 0])
        self.assertEqual([rank for rank, _ in dispatched[5:8]], [1, 1, 1])

    def test_explicit_routed_dp_rank_is_preserved(self):
        ctl = _make_controller(num_dp_ranks=2)
        tm = _make_tm(num_dp_ranks=2)

        req = GenerateReqInput(
            input_ids=[1, 2, 3],
            sampling_params={"n": 3, "max_new_tokens": 8},
            routed_dp_rank=1,
        )
        _, dispatched = _run_batch(tm, ctl, req)
        self.assertEqual([rank for rank, _ in dispatched], [1, 1, 1, 1])
        self.assertEqual([r.routed_dp_rank for _, r in dispatched], [1, 1, 1, 1])

    def test_disable_radix_cache_does_not_pin_samples(self):
        ctl = _make_controller(num_dp_ranks=2)
        tm = _make_tm(num_dp_ranks=2)

        req = GenerateReqInput(
            input_ids=[1, 2, 3],
            sampling_params={"n": 4, "max_new_tokens": 8},
        )
        _, dispatched = _run_batch(tm, ctl, req, disable_radix_cache=True)
        sample_pins = [r.routed_dp_rank for _, r in dispatched[1:]]
        sample_ranks = [rank for rank, _ in dispatched[1:]]
        self.assertEqual(sample_pins, [None, None, None, None])
        # Without pinning, round_robin spreads across both ranks.
        self.assertEqual(set(sample_ranks), {0, 1})

    def test_single_dp_rank_does_not_set_routed_dp_rank(self):
        ctl = _make_controller(num_dp_ranks=1)
        tm = _make_tm(num_dp_ranks=1)

        req = GenerateReqInput(
            input_ids=[1, 2, 3],
            sampling_params={"n": 3, "max_new_tokens": 8},
        )
        _, dispatched = _run_batch(tm, ctl, req)
        self.assertEqual(
            [r.routed_dp_rank for _, r in dispatched[1:]], [None, None, None]
        )

    def test_retiring_warmup_rank_is_not_pinned(self):
        # Case 1: rank 0 enters retiring right after warmup completes.
        ctl1 = _make_controller(num_dp_ranks=2)
        tm1 = _make_tm(num_dp_ranks=2)

        def _retire_after_warmup(rank):
            tm1._elastic_shrink_retiring.add(rank)
            ctl1._draining_slots.add(rank)

        req1 = GenerateReqInput(
            input_ids=[1, 2, 3],
            sampling_params={"n": 3, "max_new_tokens": 8},
        )
        _, dispatched1 = _run_batch(
            tm1, ctl1, req1, on_after_warmup=_retire_after_warmup
        )
        self.assertEqual(
            [r.routed_dp_rank for _, r in dispatched1[1:]], [None, None, None]
        )
        self.assertEqual([rank for rank, _ in dispatched1[1:]], [1, 1, 1])

        # Case 2: rank 0 enters retiring mid-fanout (after sample 0 is sent).
        ctl2 = _make_controller(num_dp_ranks=2)
        tm2 = _make_tm(num_dp_ranks=2)

        def _retire_after_sample0(sample_idx, _tok):
            if sample_idx == 0:
                tm2._elastic_shrink_retiring.add(0)
                ctl2._draining_slots.add(0)

        req2 = GenerateReqInput(
            input_ids=[1, 2, 3],
            sampling_params={"n": 3, "max_new_tokens": 8},
        )
        _, dispatched2 = _run_batch(
            tm2, ctl2, req2, on_after_sample_send=_retire_after_sample0
        )
        # Sample 0 pinned to rank 0; samples 1 & 2 clear the warmup pin and land on rank 1.
        self.assertEqual(
            [r.routed_dp_rank for _, r in dispatched2[1:]], [0, None, None]
        )
        self.assertEqual([rank for rank, _ in dispatched2[1:]], [0, 1, 1])


if __name__ == "__main__":
    unittest.main()
